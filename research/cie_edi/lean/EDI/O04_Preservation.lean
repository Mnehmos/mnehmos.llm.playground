/-
  EDI-M01 obligation 4 — preservation of a protected interface under accepted
  transactions; rejected-state equality.  Instantiated on the EDI02 recurrent
  semantic bank.

  Python state (audited, EDI02 `Bank.step(s, c, p)`):
    match_i = v_i ∧ eq(s_i, s);  better_i = match_i ∧ less(c, c_i)
    new = ¬any(match);  free = first(¬v)  (one-hot, first invalid slot)
    write_i = better_i ∨ (new ∧ free_i);  slot_i := (1, s, c, p) where write_i
  returning (any write, any match, new ∧ ¬any free).
-/
import EDI.Basic

namespace EDI

/-! ### Abstract transactional preservation -/

section Abstract
variable {S I : Type}

/-- One transaction: the proposal is installed iff the validator accepts it. -/
def txn (accept : S → S → Bool) (s p : S) : S := if accept s p then p else s

def runTxns (accept : S → S → Bool) : S → List S → S
  | s, [] => s
  | s, p :: ps => runTxns accept (txn accept s p) ps

/-- **O4.a Rejected-state equality.** -/
theorem txn_rejected (accept : S → S → Bool) (s p : S) (h : accept s p = false) :
    txn accept s p = s := by simp [txn, h]

/-- **O4.b Interface invariance.**  If the validator only accepts proposals that
keep the protected interface, the interface is invariant under any finite
sequence of transactions (accepted or rejected). -/
theorem interface_invariant (accept : S → S → Bool) (proj : S → I)
    (hsafe : ∀ s p, accept s p = true → proj p = proj s) :
    ∀ (props : List S) (s : S), proj (runTxns accept s props) = proj s := by
  intro props
  induction props with
  | nil => intro s; rfl
  | cons p ps ih =>
    intro s
    simp only [runTxns]
    rw [ih]
    unfold txn
    cases h : accept s p
    · rfl
    · exact hsafe s p h

end Abstract

/-! ### EDI02 bank -/

structure Slot where
  v : Bool
  key : List Bool
  cost : Nat
  pid : Nat
  deriving DecidableEq, Repr

abbrev Bank := List Slot

def firstFree : Bank → Option Nat
  | [] => none
  | sl :: r => if sl.v then (firstFree r).map (· + 1) else some 0

theorem firstFree_some : ∀ (b : Bank) (i : Nat), firstFree b = some i →
    ∃ h : i < b.length, b[i].v = false ∧ ∀ j (hj : j < i), (b[j]'(by omega)).v = true
  | [], i, h => by simp [firstFree] at h
  | sl :: r, i, h => by
    simp only [firstFree] at h
    split at h
    · next hv =>
      cases hf : firstFree r with
      | none => rw [hf] at h; simp at h
      | some i' =>
        rw [hf] at h; simp at h; subst h
        obtain ⟨hl, hv', hall⟩ := firstFree_some r i' hf
        refine ⟨by simp; omega, by simpa using hv', fun j hj => ?_⟩
        cases j with
        | zero => simpa using hv
        | succ j => simpa using hall j (by omega)
    · next hv => cases h; exact ⟨by simp, by simpa using hv, fun j hj => absurd hj (Nat.not_lt_zero _)⟩

theorem firstFree_none : ∀ (b : Bank), firstFree b = none → ∀ i (h : i < b.length), b[i].v = true
  | [], _, i, h => absurd h (Nat.not_lt_zero _)
  | sl :: r, hf, i, h => by
    simp only [firstFree] at hf
    split at hf
    · next hv =>
      cases hr : firstFree r with
      | some _ => rw [hr] at hf; simp at hf
      | none =>
        cases i with
        | zero => simpa using hv
        | succ i => simpa using firstFree_none r hr i (by simp at h; omega)
    · contradiction

def anyMatch (b : Bank) (s : List Bool) : Bool := b.any fun sl => sl.v && sl.key == s

def writeAt (b : Bank) (s : List Bool) (c : Nat) (i : Nat) (sl : Slot) : Bool :=
  (sl.v && sl.key == s && decide (c < sl.cost)) || (!anyMatch b s && firstFree b == some i)

/-- The EDI02 bank transition (all writes in parallel from the old state). -/
def bankStep (b : Bank) (s : List Bool) (c p : Nat) : Bank :=
  b.mapIdx fun i sl => if writeAt b s c i sl then ⟨true, s, c, p⟩ else sl

/-- Valid keys are pairwise distinct. -/
def UniqKeys (b : Bank) : Prop :=
  ∀ i j (hi : i < b.length) (hj : j < b.length), b[i].v = true → b[j].v = true → b[i].key = b[j].key → i = j

theorem anyMatch_iff (b : Bank) (s : List Bool) :
    anyMatch b s = true ↔ ∃ i, ∃ h : i < b.length, b[i].v = true ∧ b[i].key = s := by
  simp only [anyMatch, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨sl, hm, hv, hk⟩
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hm
    exact ⟨i, hi, hv, hk⟩
  · rintro ⟨i, hi, hv, hk⟩
    exact ⟨b[i], List.getElem_mem hi, hv, hk⟩

theorem bankStep_length (b : Bank) (s c p) : (bankStep b s c p).length = b.length := by
  simp [bankStep]

theorem bankStep_get (b : Bank) (s c p) (i : Nat) (h : i < (bankStep b s c p).length) :
    (bankStep b s c p)[i] = if writeAt b s c i (b[i]'(by simpa [bankStep_length] using h))
      then ⟨true, s, c, p⟩ else b[i]'(by simpa [bankStep_length] using h) := by
  simp [bankStep, List.getElem_mapIdx]

/-- **O4.c Rejected-state equality for EDI02.**  If no slot is written, the bank
is unchanged. -/
theorem bank_rejected (b : Bank) (s c p) (h : ∀ i (hi : i < b.length), writeAt b s c i b[i] = false) :
    bankStep b s c p = b := by
  apply List.ext_getElem (bankStep_length b s c p)
  intro i h1 h2
  rw [bankStep_get, h i h2]; rfl

/-- **O4.d Protected interface (frame).**  Every slot that is valid with a key
other than the presented one is untouched by the transition. -/
theorem bank_frame (b : Bank) (s c p) (i : Nat) (hi : i < b.length)
    (hv : b[i].v = true) (hk : b[i].key ≠ s) :
    (bankStep b s c p)[i]'(by rw [bankStep_length]; exact hi) = b[i] := by
  rw [bankStep_get]
  have h1 : (b[i].key == s) = false := by simp [hk]
  have h2 : (firstFree b == some i) = false := by
    cases hf : firstFree b with
    | none => rfl
    | some j =>
      by_cases hji : j = i
      · subst hji
        obtain ⟨_, hjv, _⟩ := firstFree_some b j hf
        exact absurd hjv (by simp [hv])
      · simp [hji]
  have : writeAt b s c i b[i] = false := by simp [writeAt, h1, h2]
  simp [this]

/-- **O4.e Refinement to a finite map, and uniqueness preservation.**  Under
unique valid keys, a step is exactly one of: no change (present and not
cheaper, or absent with the bank full), or the installation of `(s, c, p)` into
a single slot — the matching slot when strictly cheaper, else the first free
slot.  Uniqueness of valid keys is preserved. -/
theorem bank_step_cases (b : Bank) (hU : UniqKeys b) (s : List Bool) (c p : Nat) :
    (bankStep b s c p = b ∧
      ((∃ i, ∃ h : i < b.length, b[i].v = true ∧ b[i].key = s ∧ ¬ c < b[i].cost) ∨
       (anyMatch b s = false ∧ firstFree b = none))) ∨
    (∃ i, ∃ h : i < b.length, bankStep b s c p = b.set i ⟨true, s, c, p⟩ ∧
      ((b[i].v = true ∧ b[i].key = s ∧ c < b[i].cost) ∨
       (anyMatch b s = false ∧ firstFree b = some i))) := by
  cases hm : anyMatch b s
  · -- absent key
    have hnone : ∀ i (hi : i < b.length), ¬ (b[i].v = true ∧ b[i].key = s) := by
      intro i hi hc
      have := (anyMatch_iff b s).2 ⟨i, hi, hc⟩
      rw [hm] at this; contradiction
    cases hf : firstFree b with
    | none =>
      left
      refine ⟨bank_rejected b s c p (fun i hi => ?_), Or.inr ⟨rfl, rfl⟩⟩
      have hA : (b[i].v && b[i].key == s && decide (c < b[i].cost)) = false := by
        by_cases hv : b[i].v = true
        · have : ¬ b[i].key = s := fun hk => hnone i hi ⟨hv, hk⟩
          simp [hv, this]
        · simp at hv; simp [hv]
      simp [writeAt, hA, hm, hf]
    | some j =>
      right
      obtain ⟨hj, _, _⟩ := firstFree_some b j hf
      refine ⟨j, hj, ?_, Or.inr ⟨rfl, rfl⟩⟩
      apply List.ext_getElem (by simp [bankStep_length])
      intro i h1 h2
      have hib : i < b.length := by simpa [bankStep_length] using h1
      rw [bankStep_get, List.getElem_set]
      have hw : writeAt b s c i b[i] = (j == i) := by
        simp only [writeAt, hm, hf, Bool.not_false, Bool.true_and]
        have : (b[i].v && b[i].key == s && decide (c < b[i].cost)) = false := by
          by_cases hv : b[i].v = true
          · have : ¬ b[i].key = s := fun hk => hnone i hib ⟨hv, hk⟩
            simp [hv, this]
          · simp at hv; simp [hv]
        rw [this]; simp [Option.some.injEq]
      rw [hw]
      by_cases hij : j = i
      · subst hij; simp
      · simp [hij]
  · -- present key: a unique matching slot
    obtain ⟨i, hi, hv, hk⟩ := (anyMatch_iff b s).1 hm
    have hw : ∀ j (hj : j < b.length), writeAt b s c j b[j] = (decide (j = i) && decide (c < b[i].cost)) := by
      intro j hj
      simp only [writeAt, hm, Bool.not_true, Bool.false_and, Bool.or_false]
      by_cases hji : j = i
      · subst hji; simp [hv, hk]
      · have : ¬ (b[j].v = true ∧ b[j].key = s) := fun ⟨hv', hk'⟩ => hji (hU j i hj hi hv' hv (hk'.trans hk.symm))
        simp only [hji, decide_false, Bool.false_and]
        by_cases hv' : b[j].v = true
        · have hk' : ¬ b[j].key = s := fun h => this ⟨hv', h⟩
          simp [hv', hk']
        · simp at hv'; simp [hv']
    by_cases hc : c < b[i].cost
    · right
      refine ⟨i, hi, ?_, Or.inl ⟨hv, hk, hc⟩⟩
      apply List.ext_getElem (by simp [bankStep_length])
      intro j h1 h2
      have hjb : j < b.length := by simpa [bankStep_length] using h1
      rw [bankStep_get, List.getElem_set, hw j hjb]
      by_cases hji : j = i
      · subst hji; simp [hc]
      · simp [hji, Ne.symm hji]
    · left
      refine ⟨bank_rejected b s c p (fun j hj => by rw [hw j hj]; simp [hc]), Or.inl ⟨i, hi, hv, hk, hc⟩⟩

theorem uniq_after_set (b : Bank) (hU : UniqKeys b) (s : List Bool) (c p i : Nat) (hi : i < b.length)
    (hfresh : ∀ j (hj : j < b.length), j ≠ i → b[j].v = true → b[j].key ≠ s) :
    UniqKeys (b.set i ⟨true, s, c, p⟩) := by
  intro x y hx hy hvx hvy hk
  simp only [List.length_set] at hx hy
  rw [List.getElem_set] at hvx hvy
  rw [List.getElem_set, List.getElem_set] at hk
  by_cases hxi : i = x <;> by_cases hyi : i = y
  · omega
  · rw [if_pos hxi] at hvx hk; rw [if_neg hyi] at hvy hk
    exact absurd hk.symm (hfresh y hy (Ne.symm hyi) hvy)
  · rw [if_neg hxi] at hvx hk; rw [if_pos hyi] at hvy hk
    exact absurd hk (hfresh x hx (Ne.symm hxi) hvx)
  · rw [if_neg hxi] at hvx hk; rw [if_neg hyi] at hvy hk
    exact hU x y hx hy hvx hvy hk

theorem bank_uniq_preserved (b : Bank) (hU : UniqKeys b) (s : List Bool) (c p : Nat) :
    UniqKeys (bankStep b s c p) := by
  rcases bank_step_cases b hU s c p with ⟨heq, _⟩ | ⟨i, hi, heq, hcase⟩
  · rw [heq]; exact hU
  · rw [heq]
    apply uniq_after_set b hU s c p i hi
    intro j hj hji hvj hkj
    rcases hcase with ⟨hv, hk, _⟩ | ⟨hm, hf⟩
    · exact hji (hU j i hj hi hvj hv (hkj.trans hk.symm))
    · have := (anyMatch_iff b s).2 ⟨j, hj, hvj, hkj⟩
      rw [hm] at this; contradiction

/-! ### Gate-level refinement of the comparator -/

/-- MSB-first value of a bit vector (EDI02 `num`/`bits`). -/
def valB : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 2 ^ bs.length else 0) + valB bs

theorem valB_lt : ∀ bs : List Bool, valB bs < 2 ^ bs.length
  | [] => by simp [valB]
  | b :: bs => by
    have := valB_lt bs
    simp only [valB, List.length_cons, Nat.pow_succ]
    split <;> omega

/-- EDI02 `less`: `lt := lt ∨ (eq ∧ ¬aᵢ ∧ bᵢ); eq := eq ∧ ¬(aᵢ ⊕ bᵢ)`, MSB first. -/
def lessAux : Bool → Bool → List Bool → List Bool → Bool
  | lt, eq, a :: as, b :: bs => lessAux (lt || (eq && !a && b)) (eq && (a == b)) as bs
  | lt, _, _, _ => lt

/-- **O4.f (comparator refinement)** The bit-serial NAND comparator computes
unsigned `<` on equal-width MSB-first vectors. -/
theorem lessAux_correct : ∀ (as bs : List Bool) (lt eq : Bool), as.length = bs.length →
    lessAux lt eq as bs = (lt || (eq && decide (valB as < valB bs)))
  | [], [], lt, eq, _ => by simp [lessAux, valB]
  | a :: as, b :: bs, lt, eq, h => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    rw [lessAux, lessAux_correct as bs _ _ h]
    have ha := valB_lt as
    have hb := valB_lt bs
    rw [h] at ha
    simp only [valB, List.length_cons, h]
    cases a <;> cases b <;> cases lt <;> cases eq <;> simp <;> omega
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h

/-- XOR as composed in EDI02 (four NAND cells) and the multiplexer. -/
theorem xor_four_nand (a b : Bool) :
    bnand (bnand a (bnand a b)) (bnand b (bnand a b)) = (a != b) := by
  cases a <;> cases b <;> rfl

theorem mux_nand (s a b : Bool) :
    bnand (bnand (bnand (bnand s a) (bnand s a)) (bnand (bnand s a) (bnand s a)))
          (bnand (bnand (bnand (bnand s s) b) (bnand (bnand s s) b))
                 (bnand (bnand (bnand s s) b) (bnand (bnand s s) b))) = (if s then a else b) := by
  cases s <;> cases a <;> cases b <;> rfl

end EDI
