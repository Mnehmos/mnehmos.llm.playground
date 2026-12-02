/-
  EDI-M01 obligation 10 — compositional semantic geometry.

  * the lane-vector geometry `tt n` is a homomorphism from formulas to
    lane-wise NAND (`tt_nand`, proved in O03) and is semantically sufficient
    (O2: equal vectors ⇔ equivalence);
  * collisions of a *lossy* key are not equivalences; a key's collisions form a
    congruence whenever the key is itself a homomorphism, and can fail to when it
    is not;
  * counting lower bound: some Boolean function of `n` inputs needs more than
    `s` NAND cells whenever `(n+4)^(2s+1) < 2^(2^n)`.

  Python correspondence: EDI01 `key(v) = bytes(v)` over the full lane vector is
  the complete (non-lossy) key, so EDI01 collisions are genuine equivalences
  (and the neural `equal` check is redundant but sound).  EDI02 stores and
  compares the full vector.  EDI03 addresses memory by the full vector.
-/
import EDI.O03_Quotient

namespace EDI
open Expr

/-! ### Homomorphism and sufficiency -/

/-- **O10.a** Geometry = homomorphism + sufficiency: the lane geometry commutes
with composition and separates exactly the inequivalent formulas. -/
theorem geometry_hom_and_sufficient (n : Nat) {a b : Expr} (ha : a.VarsLt n) (hb : b.VarsLt n) :
    (tt n (nand a b) = List.zipWith bnand (tt n a) (tt n b)) ∧ (tt n a = tt n b ↔ Equiv a b) :=
  ⟨tt_nand n a b, tt_eq_iff_equiv ha hb⟩

/-- If a key is a homomorphism (the key of a composite is a function of the
keys of its parts), key-collision is a congruence. -/
theorem hom_key_collisions_congruence {K : Type} (key : Expr → K) (F : K → K → K)
    (hom : ∀ a b, key (nand a b) = F (key a) (key b)) (C : Ctx) {e e' : Expr}
    (h : key e = key e') : key (C.fill e) = key (C.fill e') := by
  induction C with
  | hole => exact h
  | left c r ih => simp [Ctx.fill, hom, ih]
  | right l c ih => simp [Ctx.fill, hom, ih]

/-- Projection of the lane vector onto a subset of observed lanes. -/
def obsKey (O : List (List Bool)) (e : Expr) : List Bool := O.map (fun l => e.eval (asg l))

/-- **O10.b (collision ≠ equivalence)** A lossy key (observing only the lane
`x₀ = 1`) collides `x₀` with the constant `1`, which are not equivalent. -/
theorem lossy_collision_not_equivalence :
    obsKey [[true]] (var 0) = obsKey [[true]] (const true) ∧ ¬ Equiv (var 0) (const true) := by
  refine ⟨by decide, fun h => ?_⟩
  have := h (fun _ => false)
  simp at this

/-- The lossy projection is still a homomorphism, hence its collisions are a
congruence — but a congruence coarser than semantic equivalence. -/
theorem obsKey_hom (O : List (List Bool)) (a b : Expr) :
    obsKey O (nand a b) = List.zipWith bnand (obsKey O a) (obsKey O b) := by
  unfold obsKey
  induction O with
  | nil => rfl
  | cons x t ih => simp

/-- A non-homomorphic key: the number of true lanes (popcount). -/
def popKey (n : Nat) (e : Expr) : Nat := (tt n e).count true

/-- **O10.c** Collisions of a non-homomorphic key need not be a congruence:
`x₀` and `x₁` have equal popcount over two variables, but `NAND(x₀, x₀)` and
`NAND(x₁, x₀)` do not. -/
theorem nonhom_key_not_congruence :
    popKey 2 (var 0) = popKey 2 (var 1) ∧
    popKey 2 (Ctx.fill (.left .hole (var 0)) (var 0)) ≠
      popKey 2 (Ctx.fill (.left .hole (var 0)) (var 1)) := by
  decide

/-! ### Counting lower bound -/

/-- Prefix (Polish) code of an expression over the alphabet `{0, …, n+2}`. -/
def enc : Expr → List Nat
  | var i => [i + 3]
  | const false => [1]
  | const true => [2]
  | nand a b => 0 :: (enc a ++ enc b)

theorem enc_length : ∀ e : Expr, (enc e).length = 2 * e.size + 1
  | var _ => rfl
  | const false => rfl
  | const true => rfl
  | nand a b => by simp [enc, size, enc_length a, enc_length b]; omega

theorem enc_lt {n : Nat} : ∀ {e : Expr}, e.VarsLt n → ∀ x ∈ enc e, x < n + 3
  | var i, h, x, hx => by simp [enc] at hx; simp [VarsLt] at h; omega
  | const false, _, x, hx => by simp [enc] at hx; omega
  | const true, _, x, hx => by simp [enc] at hx; omega
  | nand _ _, ⟨ha, hb⟩, x, hx => by
    simp only [enc, List.mem_cons, List.mem_append] at hx
    rcases hx with rfl | hx | hx
    · omega
    · exact enc_lt ha x hx
    · exact enc_lt hb x hx

/-- The code is prefix-free, hence uniquely decodable. -/
theorem enc_prefix_inj : ∀ (a b : Expr) (r₁ r₂ : List Nat), enc a ++ r₁ = enc b ++ r₂ → a = b
  | var i, b, r₁, r₂, h => by
    cases b with
    | var j => simp [enc] at h; rw [h.1]
    | const c => cases c <;> simp [enc] at h <;> omega
    | nand _ _ => simp [enc] at h
  | const c, b, r₁, r₂, h => by
    cases b with
    | var j => cases c <;> simp [enc] at h <;> omega
    | const d => cases c <;> cases d <;> simp_all [enc]
    | nand _ _ => cases c <;> simp [enc] at h
  | nand a₁ a₂, b, r₁, r₂, h => by
    cases b with
    | var j => simp [enc] at h
    | const d => cases d <;> simp [enc] at h
    | nand b₁ b₂ =>
      simp only [enc, List.cons_append, List.cons.injEq, true_and, List.append_assoc] at h
      have h1 := enc_prefix_inj a₁ b₁ _ _ h
      subst h1
      have h' := List.append_cancel_left h
      rw [enc_prefix_inj a₂ b₂ _ _ h']

/-- Pad a code to length `2s+1` with the blank symbol `n+3`. -/
def padEnc (n s : Nat) (e : Expr) : List Nat :=
  enc e ++ List.replicate (2 * s + 1 - (enc e).length) (n + 3)

theorem padEnc_inj (n s : Nat) {a b : Expr} (h : padEnc n s a = padEnc n s b) : a = b :=
  enc_prefix_inj a b _ _ h

theorem padEnc_length (n s : Nat) {e : Expr} (hs : e.size ≤ s) : (padEnc n s e).length = 2 * s + 1 := by
  simp [padEnc, enc_length]; omega

theorem padEnc_lt {n s : Nat} {e : Expr} (he : e.VarsLt n) : ∀ x ∈ padEnc n s e, x < n + 4 := by
  intro x hx
  simp only [padEnc, List.mem_append, List.mem_replicate] at hx
  rcases hx with hx | ⟨_, rfl⟩
  · have := enc_lt he x hx; omega
  · omega

/-- All words of length `L` over `{0, …, k-1}`. -/
def allWords (k : Nat) : Nat → List (List Nat)
  | 0 => [[]]
  | L+1 => (allWords k L).flatMap fun w => (List.range k).map (· :: w)

theorem length_allWords (k : Nat) : ∀ L, (allWords k L).length = k ^ L
  | 0 => rfl
  | L+1 => by
    simp only [allWords, List.length_flatMap, List.length_map, List.length_range]
    have : ∀ l : List (List Nat), (l.map fun _ => k).sum = k * l.length := by
      intro l; induction l with
      | nil => rfl
      | cons _ t ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; rw [Nat.mul_succ]; omega
    rw [this, length_allWords k L, Nat.pow_succ, Nat.mul_comm]

theorem mem_allWords (k : Nat) : ∀ (L : Nat) (w : List Nat),
    w.length = L → (∀ x ∈ w, x < k) → w ∈ allWords k L
  | 0, w, hl, _ => by cases w <;> simp_all [allWords]
  | L+1, w, hl, hx => by
    cases w with
    | nil => simp at hl
    | cons x t =>
      simp only [allWords, List.mem_flatMap, List.mem_map, List.mem_range]
      exact ⟨t, mem_allWords k L t (by simpa using hl) (fun y hy => hx y (by simp [hy])),
        x, hx x (by simp), rfl⟩

/-- Injective pigeonhole on lists. -/
theorem pigeonhole {α β : Type} [DecidableEq β] (g : α → β) :
    ∀ (l : List α) (m : List β), l.Nodup → (∀ x ∈ l, ∀ y ∈ l, g x = g y → x = y) →
      (∀ x ∈ l, g x ∈ m) → l.length ≤ m.length
  | [], _, _, _, _ => Nat.zero_le _
  | x :: t, m, hnd, hinj, hmem => by
    have hx : g x ∈ m := hmem x (by simp)
    have hnd' := List.nodup_cons.1 hnd
    have ih := pigeonhole g t (m.erase (g x)) hnd'.2
      (fun a ha b hb h => hinj a (by simp [ha]) b (by simp [hb]) h)
      (fun a ha => by
        have hne : g a ≠ g x := fun h =>
          hnd'.1 (hinj a (by simp [ha]) x (by simp) h ▸ ha)
        exact (List.mem_erase_of_ne hne).2 (hmem a (by simp [ha])))
    rw [List.length_erase_of_mem hx] at ih
    have : 0 < m.length := List.length_pos_of_mem hx
    simp; omega

theorem nodup_allAsg : ∀ n, (allAsg n).Nodup
  | 0 => by simp [allAsg]
  | n+1 => by
    simp only [allAsg]
    have key : ∀ l : List (List Bool), l.Nodup →
        (l.flatMap fun x => [false :: x, true :: x]).Nodup := by
      intro l hl
      induction l with
      | nil => simp
      | cons x t ih =>
        have ⟨hx, ht⟩ := List.nodup_cons.1 hl
        simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.nodup_cons,
          List.mem_cons, List.mem_flatMap, not_or, not_exists, not_and]
        refine ⟨⟨by simp, ?_⟩, ?_, ih ht⟩ <;> intro y hy <;> refine ⟨?_, ?_, by simp⟩ <;>
          intro h <;> simp at h <;> subst_vars <;> exact hx hy
    exact key _ (nodup_allAsg n)

theorem tt_length (n : Nat) (e : Expr) : (tt n e).length = 2 ^ n := by
  simp [tt, length_allAsg]

/-- **O10.d Counting lower bound.**  If `(n+4)^(2s+1) < 2^(2^n)` then some
Boolean function of `n` inputs (some lane vector of length `2^n`) is computed by
no NAND formula with at most `s` cells. -/
theorem counting_lower_bound (n s : Nat) (h : (n + 4) ^ (2 * s + 1) < 2 ^ (2 ^ n)) :
    ∃ f : List Bool, f.length = 2 ^ n ∧ ∀ e : Expr, e.VarsLt n → e.size ≤ s → tt n e ≠ f := by
  classical
  apply Classical.byContradiction
  intro hno
  have hall : ∀ f ∈ allAsg (2 ^ n), ∃ e : Expr, e.VarsLt n ∧ e.size ≤ s ∧ tt n e = f := by
    intro f hf
    apply Classical.byContradiction
    intro hne
    apply hno
    refine ⟨f, (mem_allAsg _ f).1 hf, fun e he hs heq => hne ⟨e, he, hs, heq⟩⟩
  let pick : List Bool → Expr := fun f =>
    if hf : f ∈ allAsg (2 ^ n) then Classical.choose (hall f hf) else const false
  have hpick : ∀ f ∈ allAsg (2 ^ n), (pick f).VarsLt n ∧ (pick f).size ≤ s ∧ tt n (pick f) = f := by
    intro f hf
    simp only [pick, dif_pos hf]
    exact Classical.choose_spec (hall f hf)
  have hle := pigeonhole (fun f => padEnc n s (pick f)) (allAsg (2 ^ n)) (allWords (n + 4) (2 * s + 1))
    (nodup_allAsg _)
    (fun x hx y hy hxy => by
      have := padEnc_inj n s hxy
      rw [← (hpick x hx).2.2, ← (hpick y hy).2.2, this])
    (fun x hx => mem_allWords _ _ _ (padEnc_length n s (hpick x hx).2.1) (padEnc_lt (hpick x hx).1))
  rw [length_allAsg, length_allWords] at hle
  omega

set_option exponentiation.threshold 70000 in
/-- Concrete instance: some 16-input Boolean function needs more than 7000
NAND cells (kernel-checked arithmetic, no evaluation axioms). -/
theorem sixteen_input_function_needs_7000 :
    ∃ f : List Bool, f.length = 2 ^ 16 ∧ ∀ e : Expr, e.VarsLt 16 → e.size ≤ 7000 → tt 16 e ≠ f :=
  counting_lower_bound 16 7000 (by decide +kernel)

end EDI
