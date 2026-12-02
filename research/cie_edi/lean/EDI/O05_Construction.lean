/-
  EDI-M01 obligation 5 — fair exhaustive closure contains every finite
  expression (structural induction).

  Python correspondence: EDI01 `run(n, depth, quotient=False)` builds
  `layers[0]` = the `n+2` leaves and, for every size `d`, combines *every*
  `a ∈ layers[i]` with *every* `b ∈ layers[d-1-i]` for `i < d`.  `cands` below is
  that loop body; `rawLayers` is the raw (non-quotiented) run.
-/
import EDI.O02_Semantics

namespace EDI
open Expr

/-- The EDI01 leaves for `n` inputs: variables `0..n-1`, then constants 0, 1. -/
def leaves (n : Nat) : List Expr := (List.range n).map var ++ [const false, const true]

theorem mem_leaves_var {n i : Nat} (h : i < n) : var i ∈ leaves n := by
  simp [leaves, h]

theorem mem_leaves_const (n : Nat) (b : Bool) : const b ∈ leaves n := by
  cases b <;> simp [leaves]

/-- One EDI01 layer step: all pairs from layers `i` and `d-1-i`, `i < d`. -/
def cands (L : List (List Expr)) (d : Nat) : List Expr :=
  (List.range d).flatMap fun i =>
    (L.getD i []).flatMap fun a => (L.getD (d - 1 - i) []).map fun b => nand a b

theorem mem_cands {L : List (List Expr)} {i j : Nat} {a b : Expr}
    (ha : a ∈ L.getD i []) (hb : b ∈ L.getD j []) : nand a b ∈ cands L (i + j + 1) := by
  simp only [cands, List.mem_flatMap, List.mem_range, List.mem_map]
  refine ⟨i, by omega, a, ha, b, ?_, rfl⟩
  have : i + j + 1 - 1 - i = j := by omega
  rwa [this]

theorem cands_inv {L : List (List Expr)} {d : Nat} {c : Expr} (h : c ∈ cands L d) :
    ∃ i a b, i < d ∧ a ∈ L.getD i [] ∧ b ∈ L.getD (d - 1 - i) [] ∧ c = nand a b := by
  simp only [cands, List.mem_flatMap, List.mem_range, List.mem_map] at h
  obtain ⟨i, hi, a, ha, b, hb, rfl⟩ := h
  exact ⟨i, a, b, hi, ha, hb, rfl⟩

theorem flatMap_congr' {α β : Type} {l : List α} {f g : α → List β}
    (h : ∀ x ∈ l, f x = g x) : l.flatMap f = l.flatMap g := by
  induction l with
  | nil => rfl
  | cons x t ih =>
    simp only [List.flatMap_cons]
    rw [h x (by simp), ih (fun y hy => h y (by simp [hy]))]

theorem getD_append_left {α : Type} {L M : List α} {i : Nat} {d : α} (h : i < L.length) :
    (L ++ M).getD i d = L.getD i d := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_left h]

theorem getD_snoc {α : Type} (L : List (List α)) (x : List α) (j : Nat) :
    (L ++ [x]).getD j [] = if j < L.length then L.getD j [] else if j = L.length then x else [] := by
  by_cases h : j < L.length
  · simp only [h, if_true]; exact getD_append_left h
  · simp only [h, if_false]
    by_cases h2 : j = L.length
    · subst h2; simp [List.getD_eq_getElem?_getD]
    · simp only [h2, if_false, List.getD_eq_getElem?_getD]
      rw [List.getElem?_eq_none (by simp; omega)]; rfl

/-- `cands` only reads layers below `d`. -/
theorem cands_append {L M : List (List Expr)} {d : Nat} (h : d ≤ L.length) :
    cands (L ++ M) d = cands L d := by
  unfold cands
  apply flatMap_congr'
  intro i hi
  rw [List.mem_range] at hi
  rw [getD_append_left (by omega), getD_append_left (by omega)]

/-- Raw EDI01 enumeration: layers `0..k`. -/
def rawLayers (n : Nat) : Nat → List (List Expr)
  | 0 => [leaves n]
  | k+1 => rawLayers n k ++ [cands (rawLayers n k) (k+1)]

theorem rawLayers_length (n : Nat) : ∀ k, (rawLayers n k).length = k + 1
  | 0 => rfl
  | k+1 => by simp [rawLayers, rawLayers_length n k]

theorem rawLayers_stable (n : Nat) {i k : Nat} (hi : i ≤ k) :
    ∀ k', k ≤ k' → (rawLayers n k').getD i [] = (rawLayers n k).getD i [] := by
  intro k' hk
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hk
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [← Nat.add_assoc, rawLayers, getD_append_left (by rw [rawLayers_length]; omega),
      ih (by omega)]

/-- **O5 Construction (fair exhaustive closure).**  Every finite expression over
the `n` inputs and the constants appears in the raw enumeration at the layer
equal to its size (structural induction). -/
theorem raw_complete (n : Nat) :
    ∀ e : Expr, e.VarsLt n → e ∈ (rawLayers n e.size).getD e.size [] := by
  intro e
  induction e with
  | var i => intro h; simpa [rawLayers, size] using mem_leaves_var h
  | const b => intro _; simpa [rawLayers, size] using mem_leaves_const n b
  | nand a b iha ihb =>
    intro ⟨ha, hb⟩
    have ha' := iha ha
    have hb' := ihb hb
    rw [← rawLayers_stable n (Nat.le_refl _) (a.size + b.size) (by omega)] at ha'
    rw [← rawLayers_stable n (Nat.le_refl _) (a.size + b.size) (by omega)] at hb'
    have hc := mem_cands ha' hb'
    show nand a b ∈ (rawLayers n (a.size + b.size + 1)).getD (a.size + b.size + 1) []
    rw [rawLayers, getD_snoc, rawLayers_length]
    simpa using hc

/-- Soundness of the raw enumeration: layer `i` holds exactly size-`i`,
well-scoped expressions. -/
theorem raw_sound (n : Nat) :
    ∀ k i e, e ∈ (rawLayers n k).getD i [] → e.size = i ∧ e.VarsLt n := by
  intro k
  induction k with
  | zero =>
    intro i e h
    cases i with
    | zero =>
      simp only [rawLayers, List.getD_eq_getElem?_getD, List.getElem?_cons_zero,
        Option.getD_some, leaves, List.mem_append, List.mem_map, List.mem_range,
        List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with ⟨j, hj, rfl⟩ | rfl | rfl <;> exact ⟨rfl, by simp [VarsLt, *]⟩
    | succ i => simp [rawLayers, List.getD_eq_getElem?_getD] at h
  | succ k ih =>
    intro i e h
    rw [rawLayers, getD_snoc, rawLayers_length] at h
    split at h
    · exact ih i e h
    · split at h
      · subst i
        obtain ⟨i, a, b, hi, ha, hb, rfl⟩ := cands_inv h
        obtain ⟨sa, va⟩ := ih _ _ ha
        obtain ⟨sb, vb⟩ := ih _ _ hb
        exact ⟨by simp [size, sa, sb]; omega, va, vb⟩
      · simp at h

/-- Abstract form: any family closed under NAND and containing the scoped leaves
contains every scoped expression. -/
theorem closure_contains_all (n : Nat) (P : Expr → Prop)
    (hv : ∀ i, i < n → P (var i)) (hc : ∀ b, P (const b))
    (hn : ∀ a b, P a → P b → P (nand a b)) : ∀ e : Expr, e.VarsLt n → P e := by
  intro e
  induction e with
  | var i => exact hv i
  | const b => intro _; exact hc b
  | nand a b iha ihb => intro ⟨ha, hb⟩; exact hn a b (iha ha) (ihb hb)

end EDI
