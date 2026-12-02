/-
  EDI-M01 obligation 3 — semantic quotient.

  * congruence of semantic equivalence under pure composition (one-hole NAND
    contexts);
  * context-independent additive cost: a cheaper equivalent representative is
    never worse in any context;
  * the actual EDI01 quotient enumerator (`run(n, depth, quotient=True)`: keep a
    candidate only if its lane vector is not yet in `seen`) preserves coverage
    and keeps a cheapest representative of every semantics.

  Python correspondence of `qrun`: `layers[0]` = all leaves; for `d = 1..depth`,
  candidates are generated in the order of `cands`; a candidate whose key is in
  `seen` is skipped (`continue`), otherwise it is recorded in `seen` and appended
  to the layer.  The neural equality check on collisions (`c.equal`) is an
  assertion that does not affect control flow; its correctness is O2/O10.
-/
import EDI.O05_Construction

namespace EDI
open Expr

/-! ### Congruence under pure composition -/

/-- One-hole NAND contexts. -/
inductive Ctx where
  | hole
  | left (c : Ctx) (r : Expr)
  | right (l : Expr) (c : Ctx)
  deriving Repr

def Ctx.fill : Ctx → Expr → Expr
  | hole, e => e
  | left c r, e => nand (c.fill e) r
  | right l c, e => nand l (c.fill e)

/-- **O3.a** Semantic equivalence is a congruence for every pure context. -/
theorem equiv_congr_ctx (C : Ctx) {e e' : Expr} (h : Equiv e e') :
    Equiv (C.fill e) (C.fill e') := by
  induction C with
  | hole => exact h
  | left c r ih => intro ρ; simp [Ctx.fill, ih ρ]
  | right l c ih => intro ρ; simp [Ctx.fill, ih ρ]

theorem equiv_nand {a a' b b' : Expr} (ha : Equiv a a') (hb : Equiv b b') :
    Equiv (nand a b) (nand a' b') := by
  intro ρ; simp [ha ρ, hb ρ]

/-! ### Context-independent additive cost -/

/-- Additive tree cost with arbitrary leaf costs and a per-cell cost `κ`. -/
def acost (κ : Nat) (lv : Nat → Nat) (lc : Bool → Nat) : Expr → Nat
  | var i => lv i
  | const b => lc b
  | nand a b => acost κ lv lc a + acost κ lv lc b + κ

/-- Cost contributed by the context alone. -/
def Ctx.cost (κ : Nat) (lv : Nat → Nat) (lc : Bool → Nat) : Ctx → Nat
  | hole => 0
  | left c r => c.cost κ lv lc + acost κ lv lc r + κ
  | right l c => acost κ lv lc l + c.cost κ lv lc + κ

theorem acost_fill (κ lv lc) (C : Ctx) (e : Expr) :
    acost κ lv lc (C.fill e) = C.cost κ lv lc + acost κ lv lc e := by
  induction C with
  | hole => simp [Ctx.fill, Ctx.cost]
  | left c r ih => simp [Ctx.fill, Ctx.cost, acost, ih]; omega
  | right l c ih => simp [Ctx.fill, Ctx.cost, acost, ih]; omega

/-- **O3.b** With context-independent additive costs, replacing a subexpression
by an equivalent one of no greater cost preserves semantics and never increases
cost, in every context. -/
theorem cheaper_rep_in_context (κ lv lc) (C : Ctx) {e r : Expr}
    (hsem : Equiv r e) (hcost : acost κ lv lc r ≤ acost κ lv lc e) :
    Equiv (C.fill r) (C.fill e) ∧ acost κ lv lc (C.fill r) ≤ acost κ lv lc (C.fill e) := by
  refine ⟨equiv_congr_ctx C hsem, ?_⟩
  rw [acost_fill, acost_fill]; omega

/-! ### Lane-vector geometry is a homomorphism (used here and in O10) -/

theorem tt_nand (n : Nat) (a b : Expr) :
    tt n (nand a b) = List.zipWith bnand (tt n a) (tt n b) := by
  unfold tt
  generalize allAsg n = L
  induction L with
  | nil => rfl
  | cons x t ih => simp

/-! ### The EDI01 quotient enumerator -/

/-- Process candidates in order against the `seen` key set. -/
def processCands (n : Nat) : List (List Bool) → List Expr → List Expr → List (List Bool) × List Expr
  | seen, [], layer => (seen, layer)
  | seen, c :: cs, layer =>
    if tt n c ∈ seen then processCands n seen cs layer
    else processCands n (tt n c :: seen) cs (layer ++ [c])

section PC
variable (n : Nat)

theorem pc_mono : ∀ (cs seen layer) (t : List Bool), t ∈ seen → t ∈ (processCands n seen cs layer).1
  | [], _, _, _, h => h
  | c₀ :: cs, seen, layer, t, h => by
    simp only [processCands]
    split
    · exact pc_mono cs seen layer t h
    · exact pc_mono cs _ _ t (List.mem_cons_of_mem _ h)

theorem pc_keeps : ∀ (cs seen layer), ∀ c ∈ layer, c ∈ (processCands n seen cs layer).2
  | [], _, _, _, h => h
  | c₀ :: cs, seen, layer, c, h => by
    simp only [processCands]
    split
    · exact pc_keeps cs seen layer c h
    · exact pc_keeps cs _ _ c (List.mem_append_left _ h)

theorem pc_covers : ∀ (cs seen layer), ∀ c ∈ cs, tt n c ∈ (processCands n seen cs layer).1
  | [], _, _, c, h => by simp at h
  | c₀ :: cs, seen, layer, c, h => by
    simp only [processCands]
    split
    · next hin =>
      rcases List.mem_cons.1 h with rfl | h
      · exact pc_mono n cs seen layer _ hin
      · exact pc_covers cs seen layer c h
    · next hin =>
      rcases List.mem_cons.1 h with rfl | h
      · exact pc_mono n cs _ _ _ (List.mem_cons_self ..)
      · exact pc_covers cs _ _ c h

theorem pc_origin : ∀ (cs seen layer), ∀ t ∈ (processCands n seen cs layer).1,
    t ∈ seen ∨ ∃ c ∈ (processCands n seen cs layer).2, tt n c = t
  | [], _, _, t, h => Or.inl h
  | c₀ :: cs, seen, layer, t, h => by
    simp only [processCands] at h ⊢
    split at h
    · next hin => simpa [hin] using pc_origin cs seen layer t h
    · next hin =>
      simp only [hin, if_false]
      rcases pc_origin cs _ _ t h with h' | h'
      · rcases List.mem_cons.1 h' with rfl | h'
        · right
          exact ⟨c₀, pc_keeps n cs _ _ c₀ (by simp), rfl⟩
        · exact Or.inl h'
      · exact Or.inr h'

theorem pc_layer : ∀ (cs seen layer), ∀ c ∈ (processCands n seen cs layer).2,
    c ∈ layer ∨ (c ∈ cs ∧ tt n c ∉ seen)
  | [], _, _, c, h => Or.inl h
  | c₀ :: cs, seen, layer, c, h => by
    simp only [processCands] at h
    split at h
    · next hin =>
      rcases pc_layer cs seen layer c h with h' | ⟨h₁, h₂⟩
      · exact Or.inl h'
      · exact Or.inr ⟨List.mem_cons_of_mem _ h₁, h₂⟩
    · next hin =>
      rcases pc_layer cs _ _ c h with h' | ⟨h₁, h₂⟩
      · rcases List.mem_append.1 h' with h' | h'
        · exact Or.inl h'
        · simp at h'; subst h'; exact Or.inr ⟨List.mem_cons_self .., hin⟩
      · exact Or.inr ⟨List.mem_cons_of_mem _ h₁, fun h => h₂ (List.mem_cons_of_mem _ h)⟩

end PC

structure QState where
  layers : List (List Expr)
  seen : List (List Bool)

def qinit (n : Nat) : QState := ⟨[leaves n], (leaves n).map (tt n)⟩

def qstage (n : Nat) (st : QState) : QState :=
  let r := processCands n st.seen (cands st.layers st.layers.length) []
  ⟨st.layers ++ [r.2], r.1⟩

/-- EDI01 quotient run through size `k`. -/
def qrun (n : Nat) : Nat → QState
  | 0 => qinit n
  | k+1 => qstage n (qrun n k)

/-- Invariant of the quotient run after stage `k`. -/
structure QInv (n k : Nat) (st : QState) : Prop where
  len : st.layers.length = k + 1
  sound : ∀ j r, r ∈ st.layers.getD j [] → j ≤ k ∧ r.size = j ∧ r.VarsLt n
  seenOrigin : ∀ t ∈ st.seen, ∃ j r, r ∈ st.layers.getD j [] ∧ tt n r = t
  covered : ∀ d, d ≤ k → ∀ c ∈ cands st.layers d,
    ∃ j r, j ≤ d ∧ r ∈ st.layers.getD j [] ∧ tt n r = tt n c
  repSeen : ∀ j r, r ∈ st.layers.getD j [] → tt n r ∈ st.seen
  distinct : ∀ j j' r r', r ∈ st.layers.getD j [] → r' ∈ st.layers.getD j' [] →
    tt n r = tt n r' → j = j'

theorem cands_zero (L : List (List Expr)) : cands L 0 = [] := rfl

theorem qinit_inv (n : Nat) : QInv n 0 (qinit n) where
  len := rfl
  sound := by
    intro j r h
    have h' : r ∈ (rawLayers n 0).getD j [] := h
    obtain ⟨hs, hv⟩ := raw_sound n 0 j r h'
    cases j with
    | zero => exact ⟨Nat.le_refl _, hs, hv⟩
    | succ j => simp [qinit, List.getD_eq_getElem?_getD] at h
  seenOrigin := by
    intro t ht
    simp only [qinit, List.mem_map] at ht
    obtain ⟨r, hr, rfl⟩ := ht
    exact ⟨0, r, by simpa [qinit] using hr, rfl⟩
  covered := by
    intro d hd c hc
    have : d = 0 := by omega
    subst this; simp [cands_zero] at hc
  repSeen := by
    intro j r h
    cases j with
    | zero => simp only [qinit, List.mem_map]; exact ⟨r, by simpa using h, rfl⟩
    | succ j => simp [qinit, List.getD_eq_getElem?_getD] at h
  distinct := by
    intro j j' r r' h h' _
    cases j with
    | succ j => simp [qinit, List.getD_eq_getElem?_getD] at h
    | zero =>
      cases j' with
      | zero => rfl
      | succ j' => simp [qinit, List.getD_eq_getElem?_getD] at h'

theorem qstage_inv {n k : Nat} {st : QState} (I : QInv n k st) :
    QInv n (k+1) (qstage n st) := by
  -- abbreviations
  have hlen := I.len
  let cs := cands st.layers st.layers.length
  let r := processCands n st.seen cs []
  have hcs : cs = cands st.layers (k+1) := by simp [cs, hlen]
  have getD_new : ∀ j, (st.layers ++ [r.2]).getD j [] =
      if j < k + 1 then st.layers.getD j [] else if j = k + 1 then r.2 else [] := by
    intro j; rw [getD_snoc, hlen]
  -- facts about the new layer
  have newLayer : ∀ c ∈ r.2, c ∈ cs ∧ tt n c ∉ st.seen := by
    intro c hc
    rcases pc_layer n cs st.seen [] c hc with h | h
    · simp at h
    · exact h
  show QInv n (k+1) ⟨st.layers ++ [r.2], r.1⟩
  constructor
  · simp [hlen]
  · intro j c h
    rw [getD_new] at h
    split at h
    · next hj => obtain ⟨_, h2, h3⟩ := I.sound j c h; exact ⟨by omega, h2, h3⟩
    · split at h
      · next hj =>
        subst hj
        obtain ⟨hcm, _⟩ := newLayer c h
        rw [hcs] at hcm
        obtain ⟨i, a, b, hi, ha, hb, rfl⟩ := cands_inv hcm
        obtain ⟨_, sa, va⟩ := I.sound _ _ ha
        obtain ⟨_, sb, vb⟩ := I.sound _ _ hb
        exact ⟨Nat.le_refl _, by simp [size, sa, sb]; omega, va, vb⟩
      · simp at h
  · intro t ht
    rcases pc_origin n cs st.seen [] t ht with h | ⟨c, hc, rfl⟩
    · obtain ⟨j, c, hc, rfl⟩ := I.seenOrigin t h
      obtain ⟨hj, _⟩ := I.sound j c hc
      exact ⟨j, c, by rw [getD_new, if_pos (by omega)]; exact hc, rfl⟩
    · exact ⟨k+1, c, by rw [getD_new, if_neg (by omega), if_pos rfl]; exact hc, rfl⟩
  · intro d hd c hc
    rw [cands_append (by omega)] at hc
    by_cases hdk : d ≤ k
    · obtain ⟨j, c', hj, hc', heq⟩ := I.covered d hdk c hc
      exact ⟨j, c', hj, by rw [getD_new, if_pos (by omega)]; exact hc', heq⟩
    · have hd' : d = k + 1 := by omega
      subst hd'
      have hcm : c ∈ cs := by rw [hcs]; exact hc
      have hin := pc_covers n cs st.seen [] c hcm
      rcases pc_origin n cs st.seen [] _ hin with h | ⟨c', hc', heq⟩
      · obtain ⟨j, c', hc', heq⟩ := I.seenOrigin _ h
        obtain ⟨hj, _⟩ := I.sound j c' hc'
        exact ⟨j, c', by omega, by rw [getD_new, if_pos (by omega)]; exact hc', heq⟩
      · exact ⟨k+1, c', Nat.le_refl _, by rw [getD_new, if_neg (by omega), if_pos rfl]; exact hc', heq⟩
  · intro j c h
    rw [getD_new] at h
    split at h
    · exact pc_mono n cs st.seen [] _ (I.repSeen j c h)
    · split at h
      · exact pc_covers n cs st.seen [] c (newLayer c h).1
      · simp at h
  · intro j j' c c' h h' heq
    rw [getD_new] at h h'
    split at h <;> split at h'
    · exact I.distinct j j' c c' h h' heq
    · next hj hj' =>
      split at h'
      · next hj'' =>
        exact absurd (heq ▸ I.repSeen j c h) (newLayer c' h').2
      · simp at h'
    · next hj hj' =>
      split at h
      · next hj'' => exact absurd (heq.symm ▸ I.repSeen j' c' h') (newLayer c h).2
      · simp at h
    · split at h <;> split at h' <;> first | omega | simp at h h'

theorem qrun_inv (n : Nat) : ∀ k, QInv n k (qrun n k)
  | 0 => qinit_inv n
  | k+1 => qstage_inv (qrun_inv n k)

theorem qrun_layer0 (n : Nat) : ∀ k, (qrun n k).layers.getD 0 [] = leaves n
  | 0 => by simp [qrun, qinit, List.getD_eq_getElem?_getD]
  | k+1 => by
    show ((qrun n k).layers ++ _).getD 0 [] = _
    rw [getD_append_left (by rw [(qrun_inv n k).len]; omega), qrun_layer0 n k]

/-- **O3.c Coverage.**  For every well-scoped expression of size at most `D`,
the EDI01 quotient run through `D` holds a representative with the same lane
vector in a layer no larger than the expression's size. -/
theorem quotient_coverage (n D : Nat) :
    ∀ e : Expr, e.VarsLt n → e.size ≤ D →
      ∃ j r, j ≤ e.size ∧ r ∈ (qrun n D).layers.getD j [] ∧ tt n r = tt n e := by
  have I := qrun_inv n D
  intro e
  induction e with
  | var i =>
    intro h _
    exact ⟨0, var i, Nat.le_refl _, by rw [qrun_layer0]; exact mem_leaves_var h, rfl⟩
  | const b =>
    intro _ _
    exact ⟨0, const b, Nat.le_refl _, by rw [qrun_layer0]; exact mem_leaves_const n b, rfl⟩
  | nand a b iha ihb =>
    intro ⟨ha, hb⟩ hs
    simp only [size] at hs
    obtain ⟨ja, ra, hja, hra, hta⟩ := iha ha (by omega)
    obtain ⟨jb, rb, hjb, hrb, htb⟩ := ihb hb (by omega)
    have hc := mem_cands hra hrb
    obtain ⟨j, r, hj, hr, ht⟩ := I.covered (ja + jb + 1) (by omega) _ hc
    refine ⟨j, r, by simp [size]; omega, hr, ?_⟩
    rw [ht, tt_nand, tt_nand, hta, htb]

/-- **O3.d Cheapest representative.**  Every representative kept by the
quotient run whose semantics is realized by some expression of size `≤ D` has
size at most that expression's size — the kept representative is a minimum-size
realizer, and it is semantically equivalent to the expression. -/
theorem quotient_cheapest (n D : Nat) (e : Expr) (he : e.VarsLt n) (hs : e.size ≤ D) :
    (∃ j r, r ∈ (qrun n D).layers.getD j [] ∧ Equiv r e ∧ r.size ≤ e.size) ∧
    (∀ j r, r ∈ (qrun n D).layers.getD j [] → tt n r = tt n e → r.size ≤ e.size) := by
  have I := qrun_inv n D
  obtain ⟨j, r, hj, hr, ht⟩ := quotient_coverage n D e he hs
  obtain ⟨_, hsz, hv⟩ := I.sound j r hr
  refine ⟨⟨j, r, hr, (tt_eq_iff_equiv hv he).1 ht, by omega⟩, ?_⟩
  intro j' r' hr' ht'
  obtain ⟨_, hsz', _⟩ := I.sound j' r' hr'
  have := I.distinct j' j r' r hr' hr (ht'.trans ht.symm)
  omega

/-- The quotient keeps exactly one representative per semantics across layers
(layer index is a function of the semantics). -/
theorem quotient_layer_unique (n D : Nat) {j j' : Nat} {r r' : Expr}
    (h : r ∈ (qrun n D).layers.getD j []) (h' : r' ∈ (qrun n D).layers.getD j' [])
    (ht : tt n r = tt n r') : j = j' :=
  (qrun_inv n D).distinct j j' r r' h h' ht

/-- Every semantics the quotient run discovers (every key in `seen`) is realized
by a stored representative (no phantom keys). -/
theorem quotient_seen_sound (n D : Nat) :
    ∀ t ∈ (qrun n D).seen, ∃ j r, r ∈ (qrun n D).layers.getD j [] ∧ r.VarsLt n ∧ tt n r = t := by
  intro t ht
  obtain ⟨j, r, hr, rfl⟩ := (qrun_inv n D).seenOrigin t ht
  exact ⟨j, r, hr, ((qrun_inv n D).sound j r hr).2.2, rfl⟩

end EDI
