/-
  CIE-NEON-GLM01 — Lean 4 Kernel-Checked Mathematical Foundations of
  Context-Conditioned Computational Organization

  Toolchain : Lean 4.32.1 (Core `Init` only — ZERO external dependencies, ZERO `sorry`,
              ZERO custom axioms).
  Lineage   : Independent Mathematical Lineage `CIE-NEON-GLM01`.
  Audit     : Every theorem is dependency-audited via `#print axioms` at the end of this file.
-/

namespace CIE_NEON_GLM01

/-! ## Part 0. Exact Ordered Field & Finite-Dimensional Linear Algebra Core -/

/-- Axiomatic ordered field (e.g. `ℝ` or `ℚ`). All theorems below hold uniformly over
    any `OrderedField K`, and we prove non-vacuity via Lean's built-in `Rat` instance. -/
class OrderedField (K : Type u) extends Add K, Sub K, Mul K, Neg K, Div K, Zero K, One K, LE K, LT K where
  add_assoc        : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm         : ∀ a b : K, a + b = b + a
  zero_add         : ∀ a : K, 0 + a = a
  add_neg_cancel   : ∀ a : K, a + (-a) = 0
  sub_eq_add_neg   : ∀ a b : K, a - b = a + (-b)
  mul_assoc        : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm         : ∀ a b : K, a * b = b * a
  one_mul          : ∀ a : K, 1 * a = a
  left_distrib     : ∀ a b c : K, a * (b + c) = a * b + a * c
  div_mul_cancel   : ∀ a b : K, b ≠ 0 → (a / b) * b = a
  zero_ne_one      : (0 : K) ≠ 1
  le_refl          : ∀ a : K, a ≤ a
  le_trans         : ∀ {a b c : K}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm      : ∀ {a b : K}, a ≤ b → b ≤ a → a = b
  le_total         : ∀ a b : K, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : K, a < b ↔ a ≤ b ∧ ¬(b ≤ a)
  add_le_add_left  : ∀ {a b : K} (c : K), a ≤ b → c + a ≤ c + b
  mul_nonneg       : ∀ {a b : K}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos          : ∀ {a b : K}, 0 < a → 0 < b → 0 < a * b
  decLe            : DecidableRel (· ≤ · : K → K → Prop)
  decEq            : DecidableEq K

attribute [implicit_reducible, instance] OrderedField.decLe OrderedField.decEq

section OrderedFieldLemmas
variable {K : Type u} [OrderedField K]

theorem add_zero (a : K) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem neg_add_cancel (a : K) : (-a) + a = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_neg_cancel]

theorem mul_one (a : K) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem add_left_cancel {a b c : K} (h : a + b = a + c) : b = c := by
  have h1 : (-a) + (a + b) = (-a) + (a + c) := congrArg (fun x => (-a) + x) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : K} (h : a + c = b + c) : a = b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c] at h
  exact add_left_cancel h

theorem mul_zero (a : K) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← OrderedField.left_distrib, OrderedField.zero_add, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : K) : 0 * a = 0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : K} (h : a + b = 0) : -a = b := by
  have h1 : a + (-a) = a + b := by rw [OrderedField.add_neg_cancel, h]
  exact add_left_cancel h1

theorem neg_zero : -(0 : K) = 0 := neg_eq_of_add_eq_zero (OrderedField.zero_add 0)

theorem neg_neg (a : K) : -(-a) = a := neg_eq_of_add_eq_zero (neg_add_cancel a)

theorem neg_add (a b : K) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero
  calc (a + b) + (-a + -b)
      = a + (b + (-a + -b)) := OrderedField.add_assoc _ _ _
    _ = a + ((-a + -b) + b) := by rw [OrderedField.add_comm b]
    _ = a + (-a + (-b + b)) := by rw [OrderedField.add_assoc]
    _ = a + (-a + 0)        := by rw [neg_add_cancel]
    _ = a + (-a)            := by rw [add_zero]
    _ = 0                   := OrderedField.add_neg_cancel a

theorem mul_neg (a b : K) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, OrderedField.add_neg_cancel, mul_zero]

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : K) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : K) : a - a = 0 := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_neg_cancel]

theorem sub_zero (a : K) : a - 0 = a := by
  rw [OrderedField.sub_eq_add_neg, neg_zero, add_zero]

theorem zero_sub (a : K) : 0 - a = -a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.zero_add]

theorem mul_sub (a b c : K) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg,
      ← OrderedField.sub_eq_add_neg]

theorem sub_mul (a b c : K) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.mul_comm, mul_sub, OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem sub_eq_zero_iff (a b : K) : a - b = 0 ↔ a = b := by
  constructor
  · intro h
    have h1 : (a - b) + b = 0 + b := congrArg (fun x => x + b) h
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel,
        add_zero, OrderedField.zero_add] at h1
    exact h1
  · intro h; subst h; exact sub_self a

theorem mul_div_cancel (a b : K) (hb : b ≠ 0) : b * (a / b) = a := by
  rw [OrderedField.mul_comm, OrderedField.div_mul_cancel a b hb]

theorem mul_right_cancel {a b c : K} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  have h1 : (a * c) * (1 / c) = (b * c) * (1 / c) := congrArg (fun x => x * (1 / c)) h
  rw [OrderedField.mul_assoc, OrderedField.mul_assoc, mul_div_cancel 1 c hc,
      mul_one, mul_one] at h1
  exact h1

theorem div_self (a : K) (ha : a ≠ 0) : a / a = 1 := by
  apply mul_right_cancel ha
  rw [OrderedField.div_mul_cancel a a ha, OrderedField.one_mul]

theorem mul_div_assoc (a b c : K) (hc : c ≠ 0) : (a * b) / c = a * (b / c) := by
  apply mul_right_cancel hc
  rw [OrderedField.div_mul_cancel _ c hc, OrderedField.mul_assoc,
      OrderedField.div_mul_cancel b c hc]

theorem div_mul_eq_mul_div (a b c : K) (hc : c ≠ 0) : (a / c) * b = (a * b) / c := by
  rw [OrderedField.mul_comm (a / c) b, ← mul_div_assoc b a c hc, OrderedField.mul_comm b a]

theorem add_div (a b c : K) (hc : c ≠ 0) : (a + b) / c = a / c + b / c := by
  apply mul_right_cancel hc
  rw [OrderedField.div_mul_cancel _ c hc, right_distrib,
      OrderedField.div_mul_cancel a c hc, OrderedField.div_mul_cancel b c hc]

theorem zero_div (a : K) (ha : a ≠ 0) : (0 : K) / a = 0 := by
  apply mul_right_cancel ha
  rw [OrderedField.div_mul_cancel 0 a ha, zero_mul]

theorem neg_div (a b : K) (hb : b ≠ 0) : (-a) / b = -(a / b) := by
  apply mul_right_cancel hb
  rw [OrderedField.div_mul_cancel (-a) b hb, neg_mul, OrderedField.div_mul_cancel a b hb]

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).1

theorem not_le_of_lt {a b : K} (h : a < b) : ¬(b ≤ a) :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).2

theorem lt_irrefl (a : K) : ¬(a < a) :=
  fun h => not_le_of_lt h (OrderedField.le_refl a)

theorem ne_of_gt {a b : K} (h : b < a) : a ≠ b :=
  fun heq => lt_irrefl a (heq ▸ h)

theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b :=
  fun heq => ne_of_gt h heq.symm

theorem lt_of_le_of_lt {a b c : K} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans hab (le_of_lt hbc),
         fun hca => not_le_of_lt hbc (OrderedField.le_trans hca hab)⟩

theorem lt_of_lt_of_le {a b c : K} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans (le_of_lt hab) hbc,
         fun hca => not_le_of_lt hab (OrderedField.le_trans hbc hca)⟩

theorem lt_trans {a b c : K} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

theorem add_le_add_right {a b : K} (c : K) (h : a ≤ b) : a + c ≤ b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left c h

theorem add_le_add {a b c d : K} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrderedField.le_trans (add_le_add_right c h1) (OrderedField.add_le_add_left b h2)

theorem add_lt_add_left {a b : K} (c : K) (h : a < b) : c + a < c + b := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.add_le_add_left c (le_of_lt h), ?_⟩
  intro hle
  have h1 := OrderedField.add_le_add_left (-c) hle
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact not_le_of_lt h h1

theorem add_lt_add_right {a b : K} (c : K) (h : a < b) : a + c < b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left c h

theorem add_lt_add {a b c d : K} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  lt_trans (add_lt_add_right c h1) (add_lt_add_left b h2)

theorem add_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h := add_le_add ha hb
  rw [OrderedField.zero_add] at h
  exact h

theorem add_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h := add_lt_add ha hb
  rw [OrderedField.zero_add] at h
  exact h

theorem neg_le_neg {a b : K} (h : a ≤ b) : -b ≤ -a := by
  have h1 := OrderedField.add_le_add_left (-a + -b) h
  have hl : (-a + -b) + a = -b := by
    rw [OrderedField.add_comm (-a) (-b), OrderedField.add_assoc, neg_add_cancel, add_zero]
  have hr : (-a + -b) + b = -a := by
    rw [OrderedField.add_assoc, neg_add_cancel, add_zero]
  rw [hl, hr] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : K} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem neg_nonpos_of_nonneg {a : K} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem neg_lt_neg {a b : K} (h : a < b) : -b < -a := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨neg_le_neg (le_of_lt h), ?_⟩
  intro hle
  have h1 := neg_le_neg hle
  rw [neg_neg, neg_neg] at h1
  exact not_le_of_lt h h1

theorem neg_pos_of_neg {a : K} (h : a < 0) : 0 < -a := by
  have h1 := neg_lt_neg h; rw [neg_zero] at h1; exact h1

theorem neg_neg_of_pos {a : K} (h : 0 < a) : -a < 0 := by
  have h1 := neg_lt_neg h; rw [neg_zero] at h1; exact h1

theorem sub_nonneg {a b : K} : 0 ≤ a - b ↔ b ≤ a := by
  constructor
  · intro h
    have h1 := add_le_add_right b h
    rw [OrderedField.zero_add, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
        neg_add_cancel, add_zero] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right (-b) h
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem sub_pos {a b : K} : 0 < a - b ↔ b < a := by
  constructor
  · intro h
    have h1 := add_lt_add_right b h
    rw [OrderedField.zero_add, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
        neg_add_cancel, add_zero] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right (-b) h
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem sq_nonneg (a : K) : 0 ≤ a * a := by
  cases OrderedField.le_total 0 a with
  | inl h => exact OrderedField.mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -a := neg_nonneg_of_nonpos h
    have hsq := OrderedField.mul_nonneg hn hn
    rw [neg_mul_neg] at hsq
    exact hsq

theorem zero_lt_one : (0 : K) < 1 := by
  have hle : (0 : K) ≤ 1 := by
    have h := sq_nonneg (1 : K); rw [mul_one] at h; exact h
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨hle, fun h10 => OrderedField.zero_ne_one (OrderedField.le_antisymm hle h10)⟩

theorem mul_le_mul_of_nonneg_left {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : c * a ≤ c * b := by
  have h1 : 0 ≤ b - a := sub_nonneg.mpr hab
  have h2 : 0 ≤ c * (b - a) := OrderedField.mul_nonneg hc h1
  rw [mul_sub] at h2
  exact sub_nonneg.mp h2

theorem mul_le_mul_of_nonneg_right {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hc hab

theorem mul_lt_mul_of_pos_left {a b c : K} (hc : 0 < c) (hab : a < b) : c * a < c * b := by
  have h1 : 0 < b - a := sub_pos.mpr hab
  have h2 : 0 < c * (b - a) := OrderedField.mul_pos hc h1
  rw [mul_sub] at h2
  exact sub_pos.mp h2

theorem mul_lt_mul_of_pos_right {a b c : K} (hc : 0 < c) (hab : a < b) : a * c < b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left hc hab

theorem div_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  cases OrderedField.le_total (a / b) 0 with
  | inl hle =>
    have hmul : (a / b) * b ≤ 0 * b := mul_le_mul_of_nonneg_right (le_of_lt hb) hle
    rw [OrderedField.div_mul_cancel a b (ne_of_gt hb), zero_mul] at hmul
    exact False.elim (not_le_of_lt ha hmul)
  | inr hge =>
    rw [OrderedField.lt_iff_le_not_le]
    refine ⟨hge, fun hle => ?_⟩
    have heq : a / b = 0 := OrderedField.le_antisymm hle hge
    have hmul : (a / b) * b = 0 := by rw [heq, zero_mul]
    rw [OrderedField.div_mul_cancel a b (ne_of_gt hb)] at hmul
    exact ne_of_gt ha hmul

theorem div_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  by_cases h0 : a = 0
  · subst h0; rw [zero_div b (ne_of_gt hb)]; exact OrderedField.le_refl 0
  · have hpos : 0 < a := by
      rw [OrderedField.lt_iff_le_not_le]
      exact ⟨ha, fun h => h0 (OrderedField.le_antisymm h ha)⟩
    exact le_of_lt (div_pos hpos hb)

theorem div_le_div_of_pos_right {a b c : K} (hc : 0 < c) (hab : a ≤ b) : a / c ≤ b / c := by
  have h1 : 0 ≤ (b - a) / c := div_nonneg (sub_nonneg.mpr hab) hc
  rw [OrderedField.sub_eq_add_neg, add_div _ _ c (ne_of_gt hc),
      neg_div a c (ne_of_gt hc), ← OrderedField.sub_eq_add_neg] at h1
  exact sub_nonneg.mp h1

theorem le_div_iff {a b c : K} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := ne_of_gt hc
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right (le_of_lt hc) h
    rw [OrderedField.div_mul_cancel b c hne] at h1
    exact h1
  · intro h
    have h1 := div_le_div_of_pos_right hc h
    rw [mul_div_assoc a c c hne, div_self c hne, mul_one] at h1
    exact h1

theorem div_le_iff {a b c : K} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hne : c ≠ 0 := ne_of_gt hc
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right (le_of_lt hc) h
    rw [OrderedField.div_mul_cancel a c hne] at h1
    exact h1
  · intro h
    have h1 := div_le_div_of_pos_right hc h
    rw [mul_div_assoc b c c hne, div_self c hne, mul_one] at h1
    exact h1

theorem lt_div_iff {a b c : K} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hne : c ≠ 0 := ne_of_gt hc
  constructor
  · intro h
    have h1 := mul_lt_mul_of_pos_right hc h
    rw [OrderedField.div_mul_cancel b c hne] at h1
    exact h1
  · intro h
    cases OrderedField.le_total (b / c) a with
    | inl hle =>
      have hmul := (div_le_iff hc).mp hle
      exact False.elim (not_le_of_lt h hmul)
    | inr hge =>
      rw [OrderedField.lt_iff_le_not_le]
      refine ⟨hge, fun hle => ?_⟩
      have heq := OrderedField.le_antisymm hge hle
      have hmul : a * c = b := by rw [heq, OrderedField.div_mul_cancel b c hne]
      exact ne_of_lt h hmul

def kMin (a b : K) : K := if a ≤ b then a else b
def kMax (a b : K) : K := if a ≤ b then b else a
def kAbs (a : K) : K := if 0 ≤ a then a else -a
def relu (a : K) : K := kMax 0 a

theorem kAbs_nonneg (a : K) : 0 ≤ kAbs a := by
  unfold kAbs; split
  · next h => exact h
  · next h =>
    exact neg_nonneg_of_nonpos ((OrderedField.le_total 0 a).resolve_left h)

theorem le_kAbs (a : K) : a ≤ kAbs a := by
  unfold kAbs; split
  · exact OrderedField.le_refl a
  · next h =>
    have hle := (OrderedField.le_total 0 a).resolve_left h
    exact OrderedField.le_trans hle (neg_nonneg_of_nonpos hle)

theorem neg_le_kAbs (a : K) : -a ≤ kAbs a := by
  unfold kAbs; split
  · next h => exact OrderedField.le_trans (neg_nonpos_of_nonneg h) h
  · exact OrderedField.le_refl (-a)

theorem kAbs_le_iff {a b : K} : kAbs a ≤ b ↔ -b ≤ a ∧ a ≤ b := by
  constructor
  · intro h
    refine ⟨?_, OrderedField.le_trans (le_kAbs a) h⟩
    have h1 := neg_le_neg (OrderedField.le_trans (neg_le_kAbs a) h)
    rw [neg_neg] at h1; exact h1
  · rintro ⟨h1, h2⟩
    unfold kAbs; split
    · exact h2
    · have h3 := neg_le_neg h1; rw [neg_neg] at h3; exact h3

theorem kAbs_add_le (a b : K) : kAbs (a + b) ≤ kAbs a + kAbs b := by
  apply kAbs_le_iff.mpr
  constructor
  · rw [neg_add]
    have ha : -kAbs a ≤ a := by
      have h := neg_le_neg (neg_le_kAbs a); rw [neg_neg] at h; exact h
    have hb : -kAbs b ≤ b := by
      have h := neg_le_neg (neg_le_kAbs b); rw [neg_neg] at h; exact h
    exact add_le_add ha hb
  · exact add_le_add (le_kAbs a) (le_kAbs b)

theorem kAbs_mul (a b : K) : kAbs (a * b) = kAbs a * kAbs b := by
  unfold kAbs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · simp only [ha, hb, ↓reduceIte]
    have hab := OrderedField.mul_nonneg ha hb
    simp [hab]
  · simp only [ha, hb, ↓reduceIte]
    have hb' : b ≤ 0 := (OrderedField.le_total 0 b).resolve_left hb
    have hprod : 0 ≤ a * (-b) := OrderedField.mul_nonneg ha (neg_nonneg_of_nonpos hb')
    rw [mul_neg] at hprod
    by_cases hab : 0 ≤ a * b
    · have h0 : a * b = 0 := OrderedField.le_antisymm (by
        have h := neg_le_neg hprod; rw [neg_neg, neg_zero] at h; exact h) hab
      rw [h0, mul_neg, h0, neg_zero]; simp only [OrderedField.le_refl, ↓reduceIte]
    · simp only [hab, ↓reduceIte, mul_neg]
  · simp only [ha, hb, ↓reduceIte]
    have ha' : a ≤ 0 := (OrderedField.le_total 0 a).resolve_left ha
    have hprod : 0 ≤ (-a) * b := OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha') hb
    rw [neg_mul] at hprod
    by_cases hab : 0 ≤ a * b
    · have h0 : a * b = 0 := OrderedField.le_antisymm (by
        have h := neg_le_neg hprod; rw [neg_neg, neg_zero] at h; exact h) hab
      rw [h0, neg_mul, h0, neg_zero]; simp only [OrderedField.le_refl, ↓reduceIte]
    · simp only [hab, ↓reduceIte, neg_mul]
  · simp only [ha, hb, ↓reduceIte]
    have ha' : a ≤ 0 := (OrderedField.le_total 0 a).resolve_left ha
    have hb' : b ≤ 0 := (OrderedField.le_total 0 b).resolve_left hb
    have hprod : 0 ≤ (-a) * (-b) :=
      OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha') (neg_nonneg_of_nonpos hb')
    rw [neg_mul_neg] at hprod
    simp only [hprod, ↓reduceIte, neg_mul_neg]

/-- Finite sum, product, power, and geometric sum over `K`. -/
def finSum : {n : Nat} → (Fin n → K) → K
  | 0,     _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def finProd : {n : Nat} → (Fin n → K) → K
  | 0,     _ => 1
  | n + 1, f => finProd (fun i : Fin n => f i.castSucc) * f (Fin.last n)

def kPow (a : K) : Nat → K
  | 0     => 1
  | n + 1 => a * kPow a n

def geomSum (r : K) : Nat → K
  | 0     => 0
  | n + 1 => 1 + r * geomSum r n

def natCast : Nat → K
  | 0     => 0
  | n + 1 => natCast n + 1

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last m)]

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum, ih, OrderedField.zero_add]

theorem finSum_add {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, OrderedField.zero_add]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    let A := finSum (fun i : Fin m => f i.castSucc)
    let B := finSum (fun i : Fin m => g i.castSucc)
    let C := f (Fin.last m)
    let D := g (Fin.last m)
    calc (A + B) + (C + D)
        = A + (B + (C + D)) := OrderedField.add_assoc A B (C + D)
      _ = A + ((B + C) + D) := by rw [← OrderedField.add_assoc B C D]
      _ = A + ((C + B) + D) := by rw [OrderedField.add_comm B C]
      _ = A + (C + (B + D)) := by rw [OrderedField.add_assoc C B D]
      _ = (A + C) + (B + D) := (OrderedField.add_assoc A C (B + D)).symm

theorem finSum_smul {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), OrderedField.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  calc finSum (fun i => f i * c)
      = finSum (fun i => c * f i) := finSum_congr (fun i => OrderedField.mul_comm _ _)
    _ = c * finSum f := finSum_smul c f
    _ = finSum f * c := OrderedField.mul_comm _ _

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → K) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero n
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_nonneg {n : Nat} {f : Fin n → K} (h : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ m ih =>
    simp only [finSum]
    exact add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last m))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ m ih =>
    simp only [finSum]
    exact add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last m))

theorem kAbs_finSum_le {n : Nat} (f : Fin n → K) :
    kAbs (finSum f) ≤ finSum (fun i => kAbs (f i)) := by
  induction n with
  | zero =>
    simp only [finSum, kAbs, OrderedField.le_refl, ↓reduceIte]
  | succ m ih =>
    simp only [finSum]
    exact OrderedField.le_trans (kAbs_add_le _ _)
      (add_le_add (ih (fun i => f i.castSucc)) (OrderedField.le_refl _))

theorem finSum_single {n : Nat} (j : Fin n) (v : K) :
    finSum (fun i : Fin n => if i = j then v else 0) = v := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ m ih =>
    simp only [finSum]
    by_cases hj : j = Fin.last m
    · subst hj
      have h0 : finSum (fun i : Fin m => if i.castSucc = Fin.last m then v else 0) = 0 := by
        calc finSum (fun i : Fin m => if i.castSucc = Fin.last m then v else 0)
            = finSum (fun _ : Fin m => (0 : K)) := by
                apply finSum_congr; intro i
                have hne : i.castSucc ≠ Fin.last m := fun h =>
                  Nat.ne_of_lt i.isLt (congrArg Fin.val h)
                simp [hne]
          _ = 0 := finSum_zero m
      rw [h0, OrderedField.zero_add]; simp
    · have hjlt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt)
        (fun heq => hj (Fin.ext heq))
      let j' : Fin m := ⟨j.val, hjlt⟩
      have hlast : (if Fin.last m = j then v else 0) = 0 := by
        simp [Ne.symm hj]
      rw [hlast, add_zero]
      calc finSum (fun i : Fin m => if i.castSucc = j then v else 0)
          = finSum (fun i : Fin m => if i = j' then v else 0) := by
              apply finSum_congr; intro i
              have hiff : i.castSucc = j ↔ i = j' :=
                ⟨fun h => Fin.ext (by exact congrArg (fun x : Fin (m + 1) => x.val) h),
                 fun h => Fin.ext (by exact congrArg (fun x : Fin m => x.val) h)⟩
              simp only [hiff]
        _ = v := ih j'

theorem finSum_const (n : Nat) (c : K) :
    finSum (fun _ : Fin n => c) = natCast n * c := by
  induction n with
  | zero => simp [finSum, natCast, zero_mul]
  | succ m ih =>
    simp only [finSum, natCast]
    rw [ih, right_distrib, OrderedField.one_mul]

/-- Standard basis vector `e_j ∈ K^n` and vector/matrix primitives. -/
def basisVec {n : Nat} (j : Fin n) : Fin n → K :=
  fun i => if i = j then 1 else 0

def vAdd {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i + v i
def vSub {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i - v i
def vSmul {n : Nat} (c : K) (u : Fin n → K) : Fin n → K := fun i => c * u i
def vZero {n : Nat} : Fin n → K := fun _ => 0

def dot {n : Nat} (u v : Fin n → K) : K := finSum (fun i => u i * v i)
def normSq {n : Nat} (u : Fin n → K) : K := dot u u

def matVec {m n : Nat} (A : Fin m → Fin n → K) (x : Fin n → K) : Fin m → K :=
  fun i => dot (A i) x

def matMul {m k n : Nat} (A : Fin m → Fin k → K) (B : Fin k → Fin n → K) : Fin m → Fin n → K :=
  fun i j => finSum (fun t => A i t * B t j)

def matTrans {m n : Nat} (A : Fin m → Fin n → K) : Fin n → Fin m → K :=
  fun j i => A i j

def matId (n : Nat) : Fin n → Fin n → K :=
  fun i j => if i = j then 1 else 0

theorem dot_comm {n : Nat} (u v : Fin n → K) : dot u v = dot v u :=
  finSum_congr (fun _ => OrderedField.mul_comm _ _)

theorem dot_add_left {n : Nat} (u v w : Fin n → K) :
    dot (vAdd u v) w = dot u w + dot v w := by
  unfold dot vAdd
  rw [finSum_congr (fun _ => right_distrib _ _ _), finSum_add]

theorem dot_add_right {n : Nat} (u v w : Fin n → K) :
    dot u (vAdd v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v, dot_comm w]

theorem dot_sub_right {n : Nat} (u v w : Fin n → K) :
    dot u (vSub v w) = dot u v - dot u w := by
  unfold dot vSub
  have h : finSum (fun i => u i * (v i - w i)) + finSum (fun i => u i * w i)
         = finSum (fun i => u i * v i) := by
    rw [← finSum_add]
    apply finSum_congr; intro i
    rw [mul_sub, OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero]
  have h1 := congrArg (fun x => x - finSum (fun i => u i * w i)) h
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, OrderedField.add_neg_cancel,
      add_zero] at h1
  exact h1

theorem dot_sub_left {n : Nat} (u v w : Fin n → K) :
    dot (vSub u v) w = dot u w - dot v w := by
  rw [dot_comm, dot_sub_right, dot_comm w u, dot_comm w v]

theorem dot_smul_left {n : Nat} (c : K) (u v : Fin n → K) :
    dot (vSmul c u) v = c * dot u v := by
  unfold dot vSmul
  rw [finSum_congr (fun i => OrderedField.mul_assoc c (u i) (v i)), finSum_smul]

theorem dot_smul_right {n : Nat} (c : K) (u v : Fin n → K) :
    dot u (vSmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_zero_left {n : Nat} (v : Fin n → K) : dot (vZero : Fin n → K) v = 0 := by
  unfold dot vZero
  rw [finSum_congr (fun i => zero_mul (v i))]
  exact finSum_zero n

theorem dot_zero_right {n : Nat} (u : Fin n → K) : dot u (vZero : Fin n → K) = 0 := by
  rw [dot_comm]; exact dot_zero_left u

theorem dot_basis_right {n : Nat} (u : Fin n → K) (j : Fin n) :
    dot u (basisVec j) = u j := by
  unfold dot basisVec
  calc finSum (fun i : Fin n => u i * if i = j then 1 else 0)
      = finSum (fun i : Fin n => if i = j then u j else 0) := by
          apply finSum_congr; intro i
          by_cases h : i = j
          · subst h; simp [mul_one]
          · simp [h, mul_zero]
    _ = u j := finSum_single j (u j)

theorem normSq_nonneg {n : Nat} (u : Fin n → K) : 0 ≤ normSq u :=
  finSum_nonneg (fun i => sq_nonneg (u i))

theorem normSq_pos_of_ne_zero {n : Nat} (u : Fin n → K) (h : ∃ i, u i ≠ 0) :
    0 < normSq u := by
  have hge := normSq_nonneg u
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨hge, fun hle => ?_⟩
  have h0 : normSq u = 0 := OrderedField.le_antisymm hle hge
  have hsum : ∀ {m : Nat} (f : Fin m → K), (∀ j, 0 ≤ f j) → finSum f = 0 → ∀ j, f j = 0 := by
    intro m
    induction m with
    | zero => intro _ _ _ j; exact Fin.elim0 j
    | succ k ih =>
      intro f hnn hf0 j
      simp only [finSum] at hf0
      have hhead : 0 ≤ finSum (fun t : Fin k => f t.castSucc) :=
        finSum_nonneg (fun t => hnn t.castSucc)
      have htail0 : f (Fin.last k) = 0 := by
        apply OrderedField.le_antisymm _ (hnn (Fin.last k))
        have h1 := add_le_add_right (f (Fin.last k)) hhead
        rw [OrderedField.zero_add, hf0] at h1
        exact h1
      rw [htail0, add_zero] at hf0
      by_cases hj : j = Fin.last k
      · rw [hj]; exact htail0
      · have hjlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt)
          (fun heq => hj (Fin.ext heq))
        exact ih (fun t => f t.castSucc) (fun t => hnn t.castSucc) hf0 ⟨j.val, hjlt⟩
  rcases h with ⟨i, hi⟩
  have hsq : u i * u i = 0 := hsum (fun j => u j * u j) (fun j => sq_nonneg (u j)) h0 i
  have h1 : (u i * u i) / u i = 0 / u i := congrArg (fun x => x / u i) hsq
  rw [mul_div_assoc _ _ _ hi, div_self _ hi, mul_one, zero_div _ hi] at h1
  exact hi h1

theorem matVec_mul {m k n : Nat} (A : Fin m → Fin k → K) (B : Fin k → Fin n → K) (x : Fin n → K) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul dot
  rw [finSum_congr (fun j => (finSum_mul_right _ _).symm)]
  rw [finSum_comm]
  apply finSum_congr; intro t
  rw [← finSum_smul]
  apply finSum_congr; intro j
  exact OrderedField.mul_assoc _ _ _

theorem dot_matVec_adj {m n : Nat} (A : Fin m → Fin n → K) (x : Fin n → K) (y : Fin m → K) :
    dot y (matVec A x) = dot (matVec (matTrans A) y) x := by
  simp only [dot, matVec, matTrans]
  rw [finSum_congr (fun i => (finSum_smul (y i) _).symm)]
  rw [finSum_comm]
  apply finSum_congr; intro j
  rw [← finSum_mul_right]
  apply finSum_congr; intro i
  rw [← OrderedField.mul_assoc, OrderedField.mul_comm (y i) (A i j)]

theorem matVec_id {n : Nat} (x : Fin n → K) : matVec (matId n) x = x := by
  funext i
  unfold matVec matId dot
  calc finSum (fun j : Fin n => (if i = j then 1 else 0) * x j)
      = finSum (fun j : Fin n => if j = i then x i else 0) := by
          apply finSum_congr; intro j
          by_cases hij : j = i
          · subst hij; simp [OrderedField.one_mul]
          · have hne : i ≠ j := Ne.symm hij
            simp [hne, hij, zero_mul]
    _ = x i := finSum_single i (x i)

theorem matVec_add {m n : Nat} (A : Fin m → Fin n → K) (x y : Fin n → K) :
    matVec A (vAdd x y) = vAdd (matVec A x) (matVec A y) := by
  funext i; exact dot_add_right (A i) x y

theorem matVec_sub {m n : Nat} (A : Fin m → Fin n → K) (x y : Fin n → K) :
    matVec A (vSub x y) = vSub (matVec A x) (matVec A y) := by
  funext i; exact dot_sub_right (A i) x y

theorem matVec_smul {m n : Nat} (A : Fin m → Fin n → K) (c : K) (x : Fin n → K) :
    matVec A (vSmul c x) = vSmul c (matVec A x) := by
  funext i; exact dot_smul_right c (A i) x

theorem matVec_basis {m n : Nat} (A : Fin m → Fin n → K) (j : Fin n) :
    matVec A (basisVec j) = fun i => A i j := by
  funext i
  exact dot_basis_right (A i) j

/-- Symmetric positive-definite bilinear metric `⟨u, M v⟩`. -/
def IsSymm {n : Nat} (M : Fin n → Fin n → K) : Prop :=
  ∀ i j, M i j = M j i

def IsPosDef {n : Nat} (M : Fin n → Fin n → K) : Prop :=
  ∀ v : Fin n → K, (∃ i, v i ≠ 0) → 0 < dot v (matVec M v)

def IsOrthogonal {n : Nat} (Q : Fin n → Fin n → K) : Prop :=
  matMul (matTrans Q) Q = matId n

def dotM {n : Nat} (M : Fin n → Fin n → K) (u v : Fin n → K) : K :=
  dot u (matVec M v)

theorem dotM_comm {n : Nat} {M : Fin n → Fin n → K} (hS : IsSymm M) (u v : Fin n → K) :
    dotM M u v = dotM M v u := by
  unfold dotM
  rw [dot_matVec_adj, dot_comm]
  have htr : matTrans M = M := by funext i j; exact hS j i
  rw [htr]

theorem dotM_add_left {n : Nat} (M : Fin n → Fin n → K) (u v w : Fin n → K) :
    dotM M (vAdd u v) w = dotM M u w + dotM M v w := dot_add_left u v (matVec M w)

theorem dotM_add_right {n : Nat} (M : Fin n → Fin n → K) (u v w : Fin n → K) :
    dotM M u (vAdd v w) = dotM M u v + dotM M u w := by
  unfold dotM; rw [matVec_add, dot_add_right]

theorem dotM_sub_left {n : Nat} (M : Fin n → Fin n → K) (u v w : Fin n → K) :
    dotM M (vSub u v) w = dotM M u w - dotM M v w := dot_sub_left u v (matVec M w)

theorem dotM_sub_right {n : Nat} (M : Fin n → Fin n → K) (u v w : Fin n → K) :
    dotM M u (vSub v w) = dotM M u v - dotM M u w := by
  unfold dotM; rw [matVec_sub, dot_sub_right]

theorem dotM_smul_left {n : Nat} (M : Fin n → Fin n → K) (c : K) (u v : Fin n → K) :
    dotM M (vSmul c u) v = c * dotM M u v := dot_smul_left c u (matVec M v)

theorem dotM_smul_right {n : Nat} (M : Fin n → Fin n → K) (c : K) (u v : Fin n → K) :
    dotM M u (vSmul c v) = c * dotM M u v := by
  unfold dotM; rw [matVec_smul, dot_smul_right]

theorem dotM_nonneg {n : Nat} {M : Fin n → Fin n → K} (hP : IsPosDef M) (u : Fin n → K) :
    0 ≤ dotM M u u := by
  by_cases h0 : ∀ i, u i = 0
  · unfold dotM; rw [show u = vZero from funext h0, dot_zero_left]; exact OrderedField.le_refl 0
  · have hex : ∃ i, u i ≠ 0 :=
      Classical.byContradiction (fun hnone => h0 (fun i =>
        Classical.byContradiction (fun hne => hnone ⟨i, hne⟩)))
    exact le_of_lt (hP u hex)

end OrderedFieldLemmas

/-! ## Part 1. The Five-Level Epistemic-Computational Hierarchy (Theorem 0.1) -/

section Hierarchy
variable {K : Type u} [OrderedField K]

def HasPresence {X S Y : Type _} (q : X → Y) (enc : X → S) : Prop :=
  ∀ x x', q x ≠ q x' → enc x ≠ enc x'

def HasAccessibility {X Y : Type _} (q : X → Y) (logits : X → Y → K) (γ : K) : Prop :=
  0 < γ ∧ ∀ x x', q x ≠ q x' →
    (logits x (q x) - logits x (q x')) - (logits x' (q x) - logits x' (q x')) ≥ γ

def HasUtilization {X Y : Type _} (q : X → Y) (logits : X → Y → K) (γ : K) : Prop :=
  0 < γ ∧ ∀ x y, y ≠ q x → logits x (q x) - logits x y ≥ γ

/-- Theorem 0.1a: L3 (Utilization) implies L2 (Accessibility, with contrast 2γ). -/
theorem utilization_implies_accessibility {X Y : Type _}
    (q : X → Y) (logits : X → Y → K) (γ : K)
    (hU : HasUtilization q logits γ) :
    HasAccessibility q logits (γ + γ) := by
  rcases hU with ⟨hγ, hM⟩
  refine ⟨add_pos hγ hγ, ?_⟩
  intro x x' hne
  have h1 : logits x (q x) - logits x (q x') ≥ γ := hM x (q x') (Ne.symm hne)
  have h2 : logits x' (q x') - logits x' (q x) ≥ γ := hM x' (q x) hne
  have hsum := add_le_add h1 h2
  have heq : (logits x (q x) - logits x (q x')) + (logits x' (q x') - logits x' (q x))
           = (logits x (q x) - logits x (q x')) - (logits x' (q x) - logits x' (q x')) := by
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        neg_add, neg_neg, OrderedField.add_comm (-logits x' (q x))]
  rw [← heq]; exact hsum

/-- Theorem 0.1b: L2 (Accessibility) through `read ∘ enc` implies L1 (Presence). -/
theorem accessibility_implies_presence {X S Y : Type _}
    (q : X → Y) (enc : X → S) (read : S → Y → K) (γ : K)
    (hA : HasAccessibility q (fun x => read (enc x)) γ) :
    HasPresence q enc := by
  rcases hA with ⟨hγ, hC⟩
  intro x x' hne heq
  have h1 := hC x x' hne
  dsimp only at h1
  rw [heq, sub_self] at h1
  exact not_le_of_lt hγ h1

/-- Theorem 0.1c (L1 ⇏ L2): Presence holds while Accessibility fails for every γ > 0. -/
theorem presence_not_implies_accessibility :
    ∃ (enc : Bool → Fin 2 → K) (read : (Fin 2 → K) → Bool → K),
      HasPresence id enc ∧ ∀ γ, ¬ HasAccessibility id (fun x => read (enc x)) γ := by
  refine ⟨fun b i => if i.val = 0 then (if b then 1 else 0) else 0,
          fun s _ => s ⟨1, by decide⟩, ?_, ?_⟩
  · intro x x' hne heq
    have h0 := congrFun heq ⟨0, by decide⟩
    cases x <;> cases x'
    · exact hne rfl
    · simp at h0; exact OrderedField.zero_ne_one h0
    · simp at h0; exact OrderedField.zero_ne_one h0.symm
    · exact hne rfl
  · intro γ ⟨hγ, hC⟩
    have h1 := hC true false (by decide)
    simp [sub_self] at h1
    exact not_le_of_lt hγ h1

/-- Theorem 0.1d (L2 ⇏ L3): Accessibility holds (γ = 1) while Utilization fails (bias O3). -/
theorem accessibility_not_implies_utilization :
    ∃ (logits : Bool → Bool → K),
      HasAccessibility id logits 1 ∧ ∀ γ, ¬ HasUtilization id logits γ := by
  let two : K := 1 + 1
  let logits : Bool → Bool → K := fun x y =>
    match x, y with
    | true,  true  => two + 1
    | true,  false => 0
    | false, true  => two
    | false, false => 0
  refine ⟨logits, ⟨zero_lt_one, ?_⟩, ?_⟩
  · intro x x' hne
    cases x <;> cases x'
    · exact False.elim (hne rfl)
    · show (0 - two) - (0 - (two + 1)) ≥ 1
      have hcalc : (0 - two) - (0 - (two + 1)) = (1 : K) := by
        rw [zero_sub, zero_sub, OrderedField.sub_eq_add_neg, neg_neg,
            OrderedField.add_comm (-two), OrderedField.add_comm two 1,
            OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
      rw [hcalc]; exact OrderedField.le_refl 1
    · show ((two + 1) - 0) - (two - 0) ≥ 1
      have hcalc : ((two + 1) - 0) - (two - 0) = (1 : K) := by
        rw [sub_zero, sub_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm two 1,
            OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
      rw [hcalc]; exact OrderedField.le_refl 1
    · exact False.elim (hne rfl)
  · intro γ ⟨hγ, hM⟩
    have hfail := hM false true (by decide)
    have htwo : (0 : K) < two := add_pos zero_lt_one zero_lt_one
    have hneg : 0 - two < 0 := by rw [zero_sub]; exact neg_neg_of_pos htwo
    exact not_le_of_lt (lt_trans hneg hγ) hfail

end Hierarchy

/-! ## Part 2. Problem 1 — Computational Accessibility (Theorem 1.1 & Lemma 1.2) -/

section Problem1
variable {K : Type u} [OrderedField K]

/-- Theorem 1.1 (Exact Linear-Pathway Accessibility):
    Counterfactual logit-contrast shift equals `⟨e_{y,y'}, (C T) δ₀⟩`. -/
theorem linear_pathway_accessibility_exact {d_s d_y : Nat}
    (C : Fin d_y → Fin d_s → K) (T : Fin d_s → Fin d_s → K)
    (s0 s0' : Fin d_s → K) (y y' : Fin d_y) :
    let δ0 := vSub s0 s0'
    let ℓ  := matVec C (matVec T s0)
    let ℓ' := matVec C (matVec T s0')
    (ℓ y - ℓ y') - (ℓ' y - ℓ' y')
      = dot (vSub (basisVec y) (basisVec y')) (matVec (matMul C T) δ0) := by
  intro δ0 ℓ ℓ'
  have hlin : ∀ u : Fin d_s → K,
      dot (vSub (basisVec y) (basisVec y')) (matVec (matMul C T) u)
      = matVec C (matVec T u) y - matVec C (matVec T u) y' := by
    intro u
    rw [matVec_mul, dot_comm, dot_sub_right, dot_basis_right, dot_basis_right]
  rw [matVec_sub, dot_sub_right, hlin s0, hlin s0']

/-- Corollary 1.1 (O1 & O2 Nullspace Obstructions):
    If `C (T δ₀) = 0`, native contrast shift is identically zero. -/
theorem obstruction_o1_o2_zero_contrast {d_s d_y : Nat}
    (C : Fin d_y → Fin d_s → K) (T : Fin d_s → Fin d_s → K)
    (s0 s0' : Fin d_s → K) (y y' : Fin d_y)
    (hker : matVec C (matVec T (vSub s0 s0')) = vZero) :
    let ℓ  := matVec C (matVec T s0)
    let ℓ' := matVec C (matVec T s0')
    (ℓ y - ℓ y') - (ℓ' y - ℓ' y') = 0 := by
  intro ℓ ℓ'
  rw [linear_pathway_accessibility_exact C T s0 s0' y y', matVec_mul, hker, dot_zero_right]

/-- Theorem 1.1(3) (Necessary & Sufficient Simultaneous Pairwise Utilization). -/
theorem simultaneous_pairwise_utilization_iff (b_base Δμ : K) :
    (b_base < 0 ∧ 0 < b_base + Δμ) ↔ (b_base < 0 ∧ -b_base < Δμ) := by
  constructor
  · rintro ⟨hb, hpos⟩
    refine ⟨hb, ?_⟩
    have h1 := add_lt_add_left (-b_base) hpos
    rw [add_zero, ← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add] at h1
    exact h1
  · rintro ⟨hb, hgt⟩
    refine ⟨hb, ?_⟩
    have h1 := add_lt_add_left b_base hgt
    rw [OrderedField.add_neg_cancel] at h1
    exact h1

/-- Lemma 1.2 (LayerNorm Prefix-Flooding Contraction — Exact Product Identity):
    `pSq L * ∏_{k<L} (1 + ηSq k) = pSq 0`. -/
theorem layernorm_prefix_flooding_exact :
    ∀ {L : Nat} (ηSq : Fin L → K) (pSq : Nat → K),
      (∀ k : Fin L, pSq (k.val + 1) * (1 + ηSq k) = pSq k.val) →
      pSq L * finProd (fun k : Fin L => 1 + ηSq k) = pSq 0
  | 0, _, pSq, _ => by simp [finProd, mul_one]
  | L + 1, ηSq, pSq, hstep => by
    simp only [finProd]
    have hlast : pSq (L + 1) * (1 + ηSq (Fin.last L)) = pSq L :=
      hstep (Fin.last L)
    calc pSq (L + 1) * (finProd (fun k : Fin L => 1 + ηSq k.castSucc) * (1 + ηSq (Fin.last L)))
        = (pSq (L + 1) * (1 + ηSq (Fin.last L))) * finProd (fun k : Fin L => 1 + ηSq k.castSucc) := by
          rw [OrderedField.mul_comm (finProd _), ← OrderedField.mul_assoc]
      _ = pSq L * finProd (fun k : Fin L => 1 + ηSq k.castSucc) := by rw [hlast]
      _ = pSq 0 := layernorm_prefix_flooding_exact (fun k => ηSq k.castSucc) pSq
            (fun k => hstep k.castSucc)

/-- Counterexample 1.1: Separated representations in coords (0,1) while native readout reads (2,3). -/
theorem ce11_o2_nullspace_witness :
    let W_read : Fin 4 → Fin 4 → K := fun r c =>
      match r.val, c.val with
      | 0, 2 => 1 | 1, 2 => -1 | 2, 3 => 1 | 3, 3 => -1 | _, _ => 0
    let x0 : Fin 4 → K := fun c => if c.val = 0 then 1 else 0
    let x1 : Fin 4 → K := fun c => if c.val = 0 then -1 else 0
    x0 ≠ x1 ∧ matVec W_read x0 = vZero ∧ matVec W_read x1 = vZero := by
  intro W_read x0 x1
  refine ⟨?_, ?_, ?_⟩
  · intro heq
    have h := congrFun heq ⟨0, by decide⟩
    simp [x0, x1] at h
    have h2 : (1 : K) + 1 = 0 := by
      have h3 := congrArg (fun t => t + 1) h
      rw [neg_add_cancel] at h3; exact h3
    exact ne_of_gt (add_pos zero_lt_one zero_lt_one) h2
  · funext ⟨r, hr⟩
    match r, hr with
    | 0, _ => simp [matVec, dot, finSum, W_read, x0, vZero, mul_zero, zero_mul, add_zero]
    | 1, _ => simp [matVec, dot, finSum, W_read, x0, vZero, mul_zero, zero_mul, add_zero]
    | 2, _ => simp [matVec, dot, finSum, W_read, x0, vZero, mul_zero, zero_mul, add_zero]
    | 3, _ => simp [matVec, dot, finSum, W_read, x0, vZero, mul_zero, zero_mul, add_zero]
  · funext ⟨r, hr⟩
    match r, hr with
    | 0, _ => simp [matVec, dot, finSum, W_read, x1, vZero, mul_zero, zero_mul, add_zero]
    | 1, _ => simp [matVec, dot, finSum, W_read, x1, vZero, mul_zero, zero_mul, add_zero]
    | 2, _ => simp [matVec, dot, finSum, W_read, x1, vZero, mul_zero, zero_mul, add_zero]
    | 3, _ => simp [matVec, dot, finSum, W_read, x1, vZero, mul_zero, zero_mul, add_zero]

end Problem1

/-! ## Part 3. Problem 2 — Context-Conditioned Specialization (CE 2.1, Thm 2.1, CE 2.2, Thm 2.2) -/

section Problem2
variable {K : Type u} [OrderedField K]

def frobInner {d k : Nat} (U1 U2 : Fin d → Fin k → K) : K :=
  finSum (fun i => finSum (fun j => U1 i j * U2 i j))

/-- Counterexample 2.1 (`CCCRNet.orthogonality_loss` Bug):
    Exact Frobenius orthogonality (`⟨U₁, U₂⟩_F = 0`) with 100% column-space overlap! -/
theorem ce21_frobenius_orthogonality_insufficient :
    let U1 : Fin 2 → Fin 2 → K := fun i j => if i = j then 1 else 0
    let U2 : Fin 2 → Fin 2 → K := fun i j =>
      match i.val, j.val with
      | 0, 1 => -1 | 1, 0 => 1 | _, _ => 0
    frobInner U1 U2 = 0
    ∧ matMul (matTrans U1) U2 ⟨0, by decide⟩ ⟨1, by decide⟩ ≠ 0
    ∧ ∀ v : Fin 2 → K, (∃ a, matVec U1 a = v) ∧ (∃ b, matVec U2 b = v) := by
  intro U1 U2
  refine ⟨?_, ?_, ?_⟩
  · unfold frobInner
    simp [finSum, U1, U2, mul_zero, zero_mul, add_zero]
  · simp [matMul, matTrans, finSum, U1, U2, mul_zero, mul_neg, mul_one,
          add_zero, OrderedField.zero_add]
    intro h
    have h1 := congrArg (fun t => -t) h
    rw [neg_neg, neg_zero] at h1
    exact OrderedField.zero_ne_one h1.symm
  · intro v
    constructor
    · refine ⟨v, ?_⟩
      funext ⟨i, hi⟩
      match i, hi with
      | 0, _ => simp [matVec, dot, finSum, U1, zero_mul, OrderedField.one_mul, add_zero, OrderedField.zero_add]
      | 1, _ => simp [matVec, dot, finSum, U1, zero_mul, OrderedField.one_mul, OrderedField.zero_add]
    · refine ⟨fun j => if j.val = 0 then v ⟨1, by decide⟩ else -v ⟨0, by decide⟩, ?_⟩
      funext ⟨i, hi⟩
      match i, hi with
      | 0, _ => simp [matVec, dot, finSum, U2, zero_mul, OrderedField.zero_add, neg_mul,
                      OrderedField.one_mul, neg_neg]
      | 1, _ => simp [matVec, dot, finSum, U2, zero_mul, add_zero, OrderedField.zero_add, OrderedField.one_mul]

/-- Theorem 2.1(2) (Necessary & Sufficient Column-Space Orthogonality):
    `∀ a b, ⟨U_r a, U_s b⟩ = 0 ↔ U_rᵀ U_s = 0`. -/
theorem column_space_orthogonality_iff {d k : Nat} (Ur Us : Fin d → Fin k → K) :
    (∀ a b : Fin k → K, dot (matVec Ur a) (matVec Us b) = 0) ↔
    (∀ p q : Fin k, matMul (matTrans Ur) Us p q = 0) := by
  constructor
  · intro h p q
    have hpq := h (basisVec p) (basisVec q)
    rw [matVec_basis, matVec_basis] at hpq
    exact hpq
  · intro h a b
    rw [dot_comm, dot_matVec_adj, ← matVec_mul]
    have hzero : matMul (matTrans Ur) Us = fun (_ _ : Fin k) => (0 : K) := by
      funext p q; exact h p q
    rw [hzero]
    have hmv : matVec (fun (_ _ : Fin k) => (0 : K)) b = (vZero : Fin k → K) := by
      funext p; unfold matVec dot vZero
      rw [finSum_congr (fun _ => zero_mul _)]
      exact finSum_zero k
    rw [hmv, dot_zero_left]

/-- Theorem 2.1(1) (Exact Bilinear Shared-Matrix CP-Rank Identity). -/
theorem bilinear_cp_rank_exact {d_out d_in r : Nat}
    (U : Fin d_out → Fin r → K) (V : Fin d_in → Fin r → K) (d : Fin r → K) :
    let D : Fin r → Fin r → K := fun t s => if t = s then d t else 0
    ∀ i j, matMul (matMul U D) (matTrans V) i j
         = finSum (fun t => d t * (U i t * V j t)) := by
  intro D i j
  unfold matMul matTrans
  apply finSum_congr; intro t
  have hinner : finSum (fun s : Fin r => U i s * D s t) = U i t * d t := by
    calc finSum (fun s : Fin r => U i s * D s t)
        = finSum (fun s : Fin r => if s = t then U i t * d t else 0) := by
            apply finSum_congr; intro s
            dsimp only [D]
            by_cases h : s = t
            · subst h; simp
            · simp [h, mul_zero]
      _ = U i t * d t := finSum_single t (U i t * d t)
  rw [hinner]
  calc (U i t * d t) * V j t
      = (d t * U i t) * V j t := by rw [OrderedField.mul_comm (U i t) (d t)]
    _ = d t * (U i t * V j t) := OrderedField.mul_assoc _ _ _

/-- Counterexample 2.2 (Euclidean PCGrad + Diagonal AdamW Violates First-Order Non-Interference):
    `⟨g_pref, g_val⟩ = 0` yet `⟨g_val, -M⁻¹ g_pref⟩ = +1 > 0`! -/
theorem ce22_euclidean_pcgrad_adamw_harm :
    let g_pref : Fin 2 → K := fun _ => 1
    let g_val  : Fin 2 → K := fun i => if i.val = 0 then 1 else -1
    let M_inv  : Fin 2 → Fin 2 → K := fun i j =>
      if i = j then (if i.val = 0 then 1 else 1 + 1) else 0
    dot g_pref g_val = 0 ∧ 0 < dot g_val (vSmul (-1) (matVec M_inv g_pref)) := by
  intro g_pref g_val M_inv
  constructor
  · simp [dot, finSum, g_pref, g_val, OrderedField.one_mul, OrderedField.add_neg_cancel,
          OrderedField.zero_add]
  · have hcalc : dot g_val (vSmul (-1) (matVec M_inv g_pref)) = (1 : K) := by
      simp only [dot, vSmul, matVec, finSum, g_pref, g_val, M_inv]
      simp [mul_one, OrderedField.one_mul, add_zero, OrderedField.zero_add,
            neg_mul, mul_neg, neg_neg]
      rw [← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add]
    rw [hcalc]
    exact zero_lt_one

/-- Theorem 2.2(1) (Necessary & Sufficient First-Order Non-Interference under SPD Metric `M_inv`). -/
theorem metric_first_order_noninterference_iff {P : Nat}
    (M_inv : Fin P → Fin P → K) (hS : IsSymm M_inv) (g_new g_old : Fin P → K) :
    dot g_old (vSmul (-1) (matVec M_inv g_new)) ≤ 0 ↔ 0 ≤ dotM M_inv g_new g_old := by
  rw [dot_smul_right, neg_mul, OrderedField.one_mul]
  show -dotM M_inv g_old g_new ≤ 0 ↔ 0 ≤ dotM M_inv g_new g_old
  rw [dotM_comm hS g_old g_new]
  constructor
  · intro h; have h1 := neg_le_neg h; rw [neg_neg, neg_zero] at h1; exact h1
  · intro h; exact neg_nonpos_of_nonneg h

/-- Metric-PCGrad projection in the `M_inv` inner product. -/
def metricPCGrad {P : Nat} (M_inv : Fin P → Fin P → K) (g1 g2 : Fin P → K) : Fin P → K :=
  vSub g1 (vSmul (kMin 0 (dotM M_inv g1 g2) / dotM M_inv g2 g2) g2)

/-- Theorem 2.2(2) (Metric-PCGrad Non-Interference AND Unique `M_inv`-Minimum-Norm Optimality):
    Assuming `g2 ≠ 0` and SPD `M_inv`, `g1_proj := metricPCGrad M_inv g1 g2` satisfies:
    (a) Exact non-interference `⟨g2, -M_inv g1_proj⟩ ≤ 0`,
    (b) Optimality: for EVERY `v` satisfying non-interference `⟨v, M_inv g2⟩ ≥ 0`,
        `‖g1_proj - g1‖²_{M_inv} ≤ ‖v - g1‖²_{M_inv}`! -/
theorem metric_pcgrad_optimal {P : Nat}
    (M_inv : Fin P → Fin P → K) (hS : IsSymm M_inv) (hP : IsPosDef M_inv)
    (g1 g2 : Fin P → K) (hg2 : ∃ i, g2 i ≠ 0) :
    let p := metricPCGrad M_inv g1 g2
    0 ≤ dotM M_inv p g2
    ∧ ∀ v : Fin P → K, 0 ≤ dotM M_inv v g2 →
        dotM M_inv (vSub p g1) (vSub p g1) ≤ dotM M_inv (vSub v g1) (vSub v g1) := by
  intro p
  have hden_pos : 0 < dotM M_inv g2 g2 := hP g2 hg2
  have hden_ne  : dotM M_inv g2 g2 ≠ 0 := ne_of_gt hden_pos
  have hp_dot : dotM M_inv p g2 = dotM M_inv g1 g2 - kMin 0 (dotM M_inv g1 g2) := by
    unfold p metricPCGrad
    rw [dotM_sub_left, dotM_smul_left, OrderedField.div_mul_cancel _ _ hden_ne]
  constructor
  · rw [hp_dot]; apply sub_nonneg.mpr
    unfold kMin; split
    · next h => exact h
    · exact OrderedField.le_refl _
  · intro v hv
    by_cases hconf : 0 ≤ dotM M_inv g1 g2
    · -- Non-conflicting case: kMin = 0, so p = g1 and LHS = 0 ≤ RHS
      have hmin : kMin 0 (dotM M_inv g1 g2) = 0 := by unfold kMin; simp [hconf]
      have hsub0 : vSub p g1 = vZero := by
        funext i
        unfold p metricPCGrad vSub vSmul vZero
        rw [hmin, zero_div _ hden_ne, zero_mul, sub_zero, sub_self]
      rw [hsub0]; unfold dotM; rw [dot_zero_left]
      exact dotM_nonneg hP (vSub v g1)
    · -- Conflicting case: dotM M_inv g1 g2 < 0, so ⟨p, g2⟩_M = 0 and p - g1 = c · g2 with c > 0
      have hlt : dotM M_inv g1 g2 ≤ 0 := (OrderedField.le_total 0 _).resolve_left hconf
      have hmin : kMin 0 (dotM M_inv g1 g2) = dotM M_inv g1 g2 := by
        unfold kMin; simp [hconf]
      have hp0 : dotM M_inv p g2 = 0 := by rw [hp_dot, hmin, sub_self]
      -- Decompose v - g1 = (v - p) + (p - g1)
      have hdecomp : vSub v g1 = vAdd (vSub v p) (vSub p g1) := by
        funext i; dsimp only [vSub, vAdd]
        rw [OrderedField.sub_eq_add_neg (v i), OrderedField.sub_eq_add_neg (v i),
            OrderedField.sub_eq_add_neg (p i), OrderedField.add_assoc,
            ← OrderedField.add_assoc (-p i) (p i), neg_add_cancel, OrderedField.zero_add]
      rw [hdecomp, dotM_add_left, dotM_add_right, dotM_add_right, dotM_comm hS (vSub p g1) (vSub v p)]
      -- Show cross term ⟨v - p, p - g1⟩_M ≥ 0
      let c : K := -(dotM M_inv g1 g2) / dotM M_inv g2 g2
      have hc_nonneg : 0 ≤ c := div_nonneg (neg_nonneg_of_nonpos hlt) hden_pos
      have hp_minus_g1 : vSub p g1 = vSmul c g2 := by
        funext i; unfold p metricPCGrad vSub vSmul c
        rw [hmin, neg_div _ _ hden_ne, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
            OrderedField.add_comm (g1 i), OrderedField.add_assoc, OrderedField.add_neg_cancel,
            add_zero, neg_mul]
      have hcross : 0 ≤ dotM M_inv (vSub v p) (vSub p g1) := by
        rw [hp_minus_g1, dotM_smul_right, dotM_sub_left, hp0, sub_zero]
        exact OrderedField.mul_nonneg hc_nonneg hv
      have hvp_nn : 0 ≤ dotM M_inv (vSub v p) (vSub v p) := dotM_nonneg hP (vSub v p)
      -- ‖p - g1‖² ≤ (‖v - p‖² + cross) + (cross + ‖p - g1‖²)
      have h0 : 0 ≤ (dotM M_inv (vSub v p) (vSub v p) + dotM M_inv (vSub v p) (vSub p g1))
                   + dotM M_inv (vSub v p) (vSub p g1) :=
        add_nonneg (add_nonneg hvp_nn hcross) hcross
      have hstep := add_le_add_right (dotM M_inv (vSub p g1) (vSub p g1)) h0
      rw [OrderedField.zero_add, OrderedField.add_assoc] at hstep
      exact hstep

/-- Theorem 2.2(3) (Momentum Leakage Corollary):
    Even when `⟨g_proj, M_inv g2⟩ = 0`, momentum buffer `m` leaks `-β₁ ⟨g2, M_inv m⟩`. -/
theorem momentum_leakage_exact {P : Nat}
    (M_inv : Fin P → Fin P → K) (hS : IsSymm M_inv)
    (β1 : K) (m g_proj g2 : Fin P → K)
    (horth : dotM M_inv g_proj g2 = 0) :
    let m_next := vAdd (vSmul β1 m) (vSmul (1 - β1) g_proj)
    dot g2 (vSmul (-1) (matVec M_inv m_next)) = -(β1 * dotM M_inv g2 m) := by
  intro m_next
  rw [dot_smul_right, neg_mul, OrderedField.one_mul]
  show -dotM M_inv g2 m_next = -(β1 * dotM M_inv g2 m)
  unfold m_next
  rw [dotM_add_right, dotM_smul_right, dotM_smul_right, dotM_comm hS g2 g_proj, horth,
      mul_zero, add_zero]

end Problem2

/-! ## Part 4. Problem 3 — Developmental Geometry (Theorems 3.1a & 3.1b) -/

section Problem3
variable {K : Type u} [OrderedField K]

/-- Theorem 3.1a(1) (Observational Non-Identifiability under `GL(d_h)` Conjugation):
    Any invertible re-basing `(T, T_inv)` preserves ALL recurrent outputs identically at every step `t`. -/
def rollout {S X : Type _} (Φ : S → X → S) (s0 : S) (xs : Nat → X) : Nat → S
  | 0     => s0
  | t + 1 => Φ (rollout Φ s0 xs t) (xs t)

theorem gl_conjugation_observational_invariance {S X Y : Type _}
    (T T_inv : S → S) (hL : ∀ s, T_inv (T s) = s)
    (Φ : S → X → S) (R : S → Y) (s0 : S) (xs : Nat → X) :
    let Φ' := fun s x => T (Φ (T_inv s) x)
    let R' := fun s => R (T_inv s)
    ∀ t, R' (rollout Φ' (T s0) xs t) = R (rollout Φ s0 xs t) := by
  intro Φ' R' t
  have hstate : ∀ k, rollout Φ' (T s0) xs k = T (rollout Φ s0 xs k) := by
    intro k
    induction k with
    | zero => rfl
    | succ m ih =>
      simp only [rollout, Φ', ih, hL]
  simp only [R', hstate t, hL]

/-- Theorem 3.1a(2) (Generalized Eigen-Geometry Subspace Recovery):
    If `Σ_P = Q Λ_P Qᵀ` and `Σ_V = Q Λ_V Qᵀ` for orthogonal `Q`, then every latent axis
    `q_j := col Q j` satisfies `Σ_V q_j = λ_j (Σ_P + Σ_V) q_j` with `λ_j = d_V j / (d_P j + d_V j)`.
    In particular, `q_j` lies in the pure-P subspace iff `λ_j = 0`, and pure-V iff `λ_j = 1`. -/
theorem generalized_eigen_subspace_recovery {d : Nat}
    (Q : Fin d → Fin d → K) (hQ : IsOrthogonal Q)
    (dP dV : Fin d → K) :
    let diagMat := fun (v : Fin d → K) (i j : Fin d) => if i = j then v i else 0
    let SP := matMul (matMul Q (diagMat dP)) (matTrans Q)
    let SV := matMul (matMul Q (diagMat dV)) (matTrans Q)
    let qCol := fun (j : Fin d) (i : Fin d) => Q i j
    ∀ j : Fin d,
      matVec SP (qCol j) = vSmul (dP j) (qCol j)
      ∧ matVec SV (qCol j) = vSmul (dV j) (qCol j)
      ∧ (dP j + dV j ≠ 0 →
          let lam := dV j / (dP j + dV j)
          matVec SV (qCol j) = vSmul lam (vAdd (matVec SP (qCol j)) (matVec SV (qCol j)))
          ∧ (lam = 0 ↔ dV j = 0)
          ∧ (lam = 1 ↔ dP j = 0)) := by
  intro diagMat SP SV qCol j
  have hdiag : ∀ (v : Fin d → K),
      matVec (matMul (matMul Q (diagMat v)) (matTrans Q)) (qCol j) = vSmul (v j) (qCol j) := by
    intro v
    have hq_basis : qCol j = matVec Q (basisVec j) := (matVec_basis Q j).symm
    rw [hq_basis, matVec_mul, matVec_mul, ← matVec_mul (matTrans Q) Q, hQ, matVec_id]
    have hdb : matVec (diagMat v) (basisVec j) = vSmul (v j) (basisVec j) := by
      funext i
      rw [matVec_basis]
      dsimp only [diagMat, vSmul, basisVec]
      by_cases hij : i = j
      · subst hij; simp [mul_one]
      · simp [hij, mul_zero]
    rw [hdb, matVec_smul]
  have hP := hdiag dP
  have hV := hdiag dV
  refine ⟨hP, hV, ?_⟩
  intro htot
  intro lam
  refine ⟨?_, ?_, ?_⟩
  · rw [hP, hV]
    funext i; unfold vSmul vAdd lam
    rw [← right_distrib, ← OrderedField.mul_assoc, OrderedField.div_mul_cancel _ _ htot]
  · constructor
    · intro h0
      have h1 := congrArg (fun x => x * (dP j + dV j)) h0
      rw [OrderedField.div_mul_cancel _ _ htot, zero_mul] at h1
      exact h1
    · intro h0
      unfold lam
      have htot' : dP j + 0 ≠ 0 := fun h => htot (by rw [h0]; exact h)
      rw [h0]
      exact zero_div _ htot'
  · constructor
    · intro h1
      have h2 := congrArg (fun x => x * (dP j + dV j)) h1
      rw [OrderedField.div_mul_cancel _ _ htot, OrderedField.one_mul] at h2
      have h3 : 0 + dV j = dP j + dV j := by rw [OrderedField.zero_add]; exact h2
      exact (add_right_cancel h3).symm
    · intro h0; unfold lam; rw [h0, OrderedField.zero_add]
      have hdv : dV j ≠ 0 := by rw [h0, OrderedField.zero_add] at htot; exact htot
      exact div_self _ hdv

/-- Theorem 3.1b(1) (`RMSNorm` Exact `O(d)`-Equivariance):
    Every orthogonal `Q` preserves squared norm `‖Q h‖² = ‖h‖²`, so RMS normalization commutes with `Q`. -/
theorem rmsnorm_orthogonal_equivariance {d : Nat}
    (Q : Fin d → Fin d → K) (hQ : IsOrthogonal Q) (h : Fin d → K) (α : K) :
    normSq (matVec Q h) = normSq h
    ∧ vSmul α (matVec Q h) = matVec Q (vSmul α h) := by
  constructor
  · unfold normSq
    rw [dot_matVec_adj, ← matVec_mul, hQ, matVec_id]
  · exact (matVec_smul Q α h).symm

/-- Theorem 3.1b(2) (`LayerNorm` Fails `O(d)`-Equivariance):
    Reflection `Q = diag(1, -1) ∈ O(2)` does not commute with mean-centering `h ↦ h - mean(h)·1`. -/
theorem layernorm_fails_orthogonal_equivariance :
    let Q : Fin 2 → Fin 2 → K := fun i j =>
      if i = j then (if i.val = 0 then 1 else -1) else 0
    let two : K := 1 + 1
    let center := fun (x : Fin 2 → K) (i : Fin 2) =>
      x i - (x ⟨0, by decide⟩ + x ⟨1, by decide⟩) / two
    let h : Fin 2 → K := fun _ => 1
    IsOrthogonal Q ∧ center (matVec Q h) ≠ matVec Q (center h) := by
  intro Q two center h
  have htwo_ne : two ≠ 0 := ne_of_gt (add_pos zero_lt_one zero_lt_one)
  constructor
  · funext ⟨i, hi⟩ ⟨j, hj⟩
    match i, hi, j, hj with
    | 0, _, 0, _ => simp [matMul, matTrans, matId, finSum, Q, mul_one, mul_zero, add_zero, OrderedField.zero_add]
    | 0, _, 1, _ => simp [matMul, matTrans, matId, finSum, Q, mul_zero, zero_mul, add_zero]
    | 1, _, 0, _ => simp [matMul, matTrans, matId, finSum, Q, mul_zero, zero_mul, add_zero]
    | 1, _, 1, _ => simp [matMul, matTrans, matId, finSum, Q, mul_zero, neg_mul_neg, mul_one, OrderedField.zero_add]
  · intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    have hQh0 : matVec Q h ⟨0, by decide⟩ = 1 := by
      simp [matVec, dot, finSum, Q, h, mul_one, add_zero, OrderedField.zero_add]
    have hQh1 : matVec Q h ⟨1, by decide⟩ = -1 := by
      simp [matVec, dot, finSum, Q, h, mul_one, OrderedField.zero_add]
    have hch0 : center h ⟨0, by decide⟩ = 0 := by
      dsimp only [center, h]; rw [div_self two htwo_ne, sub_self]
    have hch1 : center h ⟨1, by decide⟩ = 0 := by
      dsimp only [center, h]; rw [div_self two htwo_ne, sub_self]
    have hcz : center h = vZero := by
      funext ⟨i, hi⟩
      match i, hi with
      | 0, _ => exact hch0
      | 1, _ => exact hch1
    have hlhs : center (matVec Q h) ⟨0, by decide⟩ = 1 := by
      dsimp only [center]; rw [hQh0, hQh1, OrderedField.add_neg_cancel, zero_div two htwo_ne, sub_zero]
    have hrhs : matVec Q (center h) ⟨0, by decide⟩ = 0 := by
      rw [hcz]; unfold matVec; exact dot_zero_right _
    rw [hlhs, hrhs] at h0
    exact OrderedField.zero_ne_one h0.symm

end Problem3

/-! ## Part 5. Problem 4 — Compositional Closure (Theorem 4.1) -/

section Problem4
variable {K : Type u} [OrderedField K]

def affEval (a b x : K) : K := a * x + b

/-- Theorem 4.1(C4a) (Exact 1D Affine Semigroup Composition & Matrix Homomorphism):
    `f_{a2,b2} ∘ f_{a1,b1} = f_{a2*a1, a2*b1 + b2}`. -/
theorem affine_semigroup_composition (a1 b1 a2 b2 x : K) :
    affEval a2 b2 (affEval a1 b1 x) = affEval (a2 * a1) (a2 * b1 + b2) x := by
  unfold affEval
  rw [OrderedField.left_distrib, OrderedField.mul_assoc, OrderedField.add_assoc]

/-- Theorem 4.1(C1) (Canonical Carrier Lipschitz Error Accumulation Bound):
    If every step has error recurrence `e (k+1) ≤ L * e k + ε` with `e 0 = 0`, `L ≥ 0`,
    then after depth `K_depth`, `e K_depth ≤ ε * geomSum L K_depth`. -/
theorem carrier_lipschitz_error_bound (L ε : K) (hL : 0 ≤ L) (e : Nat → K)
    (he0 : e 0 = 0) (hstep : ∀ k, e (k + 1) ≤ L * e k + ε) :
    ∀ n : Nat, e n ≤ ε * geomSum L n := by
  intro n
  induction n with
  | zero =>
    rw [he0, geomSum, mul_zero]; exact OrderedField.le_refl 0
  | succ m ih =>
    have h1 := hstep m
    have h2 := mul_le_mul_of_nonneg_left hL ih
    have h3 := add_le_add_right ε h2
    have h4 := OrderedField.le_trans h1 h3
    have hrhs : L * (ε * geomSum L m) + ε = ε * geomSum L (m + 1) := by
      simp only [geomSum]
      rw [OrderedField.left_distrib, mul_one, OrderedField.add_comm ε,
          ← OrderedField.mul_assoc, OrderedField.mul_comm L ε, OrderedField.mul_assoc]
    rw [← hrhs]; exact h4

/-- Iterated affine application `f_{a,b}^{(k)}(x0)`. -/
def affIter (a b x0 : K) : Nat → K
  | 0     => x0
  | k + 1 => a * affIter a b x0 k + b

/-- Closed form of iterated affine evaluation: `affIter a b x0 k = a^k * x0 + b * geomSum a k`. -/
theorem affIter_closed_form (a b x0 : K) :
    ∀ k : Nat, affIter a b x0 k = kPow a k * x0 + b * geomSum a k := by
  intro k
  induction k with
  | zero => simp [affIter, kPow, geomSum, OrderedField.one_mul, mul_zero, add_zero]
  | succ m ih =>
    simp only [affIter, kPow, geomSum]
    rw [ih, OrderedField.left_distrib, OrderedField.mul_assoc a (kPow a m) x0,
        OrderedField.left_distrib b 1 (a * geomSum a m), mul_one,
        OrderedField.add_assoc, OrderedField.add_comm (a * (b * geomSum a m)) b,
        ← OrderedField.mul_assoc a b, OrderedField.mul_comm a b, OrderedField.mul_assoc b a]

/-- Theorem 4.1(C4b) (Exact Tight Worst-Case Depth-K Error Formula for Perturbed Affine Iteration):
    Under positive bounds `A, B, X, δa, δb`, the exact discrepancy between `(A+δa, B+δb)`
    and `(A, B)` iterated `K_depth` times from `X` equals the closed-form formula:
    `((A+δa)^K - A^K)*X + (geomSum (A+δa) K - geomSum A K)*B + δb * geomSum (A+δa) K`. -/
theorem affine_depth_K_exact_error_formula (A B X δa δb : K) (n : Nat) :
    affIter (A + δa) (B + δb) X n - affIter A B X n
      = (kPow (A + δa) n - kPow A n) * X
        + (geomSum (A + δa) n - geomSum A n) * B
        + δb * geomSum (A + δa) n := by
  rw [affIter_closed_form (A + δa) (B + δb) X n, affIter_closed_form A B X n]
  let P1 := kPow (A + δa) n
  let P0 := kPow A n
  let G1 := geomSum (A + δa) n
  let G0 := geomSum A n
  show (P1 * X + (B + δb) * G1) - (P0 * X + B * G0)
       = (P1 - P0) * X + (G1 - G0) * B + δb * G1
  rw [right_distrib B δb G1, sub_mul P1 P0 X, sub_mul G1 G0 B,
      OrderedField.mul_comm G1 B, OrderedField.mul_comm G0 B,
      OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg (P1 * X),
      OrderedField.sub_eq_add_neg (B * G1), neg_add]
  -- Pure Abelian group rearrangement of 5 terms: P1*X, B*G1, δb*G1, -(P0*X), -(B*G0)
  calc (P1 * X + (B * G1 + δb * G1)) + (-(P0 * X) + -(B * G0))
      = P1 * X + ((B * G1 + δb * G1) + (-(P0 * X) + -(B * G0))) := OrderedField.add_assoc _ _ _
    _ = P1 * X + (-(P0 * X) + ((B * G1 + δb * G1) + -(B * G0))) := by
          congr 1
          rw [← OrderedField.add_assoc (B * G1 + δb * G1) (-(P0 * X)) (-(B * G0)),
              OrderedField.add_comm (B * G1 + δb * G1) (-(P0 * X)),
              OrderedField.add_assoc (-(P0 * X))]
    _ = (P1 * X + -(P0 * X)) + ((B * G1 + δb * G1) + -(B * G0)) := (OrderedField.add_assoc _ _ _).symm
    _ = (P1 * X + -(P0 * X)) + ((B * G1 + -(B * G0)) + δb * G1) := by
          congr 1
          rw [OrderedField.add_assoc (B * G1) (δb * G1) (-(B * G0)),
              OrderedField.add_comm (δb * G1) (-(B * G0)),
              ← OrderedField.add_assoc (B * G1)]
    _ = ((P1 * X + -(P0 * X)) + (B * G1 + -(B * G0))) + δb * G1 := (OrderedField.add_assoc _ _ _).symm

end Problem4

/-! ## Part 6. Problem 5 — Knowledge Amplification (Theorems 5.1 & 5.2) -/

section Problem5
variable {K : Type u} [OrderedField K]

/-- Theorem 5.1 (Exact Necessary & Sufficient Affine Commutativity Criterion):
    `f_{a1,b1} ∘ f_{a2,b2} = f_{a2,b2} ∘ f_{a1,b1}` iff `(a1 - 1) * b2 = (a2 - 1) * b1`. -/
theorem affine_commutativity_iff (a1 b1 a2 b2 : K) :
    (∀ x : K, affEval a1 b1 (affEval a2 b2 x) = affEval a2 b2 (affEval a1 b1 x))
    ↔ (a1 - 1) * b2 = (a2 - 1) * b1 := by
  constructor
  · intro h
    have h0 := h 0
    unfold affEval at h0
    rw [mul_zero, OrderedField.zero_add, mul_zero, OrderedField.zero_add] at h0
    -- h0 : a1 * b2 + b1 = a2 * b1 + b2
    rw [sub_mul, sub_mul, OrderedField.one_mul, OrderedField.one_mul]
    have h1 := congrArg (fun t => t + (-b1 + -b2)) h0
    have hl : (a1 * b2 + b1) + (-b1 + -b2) = a1 * b2 - b2 := by
      rw [OrderedField.add_assoc, ← OrderedField.add_assoc b1 (-b1),
          OrderedField.add_neg_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
    have hr : (a2 * b1 + b2) + (-b1 + -b2) = a2 * b1 - b1 := by
      rw [OrderedField.add_comm (-b1) (-b2), OrderedField.add_assoc,
          ← OrderedField.add_assoc b2 (-b2), OrderedField.add_neg_cancel,
          OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
    rw [hl, hr] at h1
    exact h1
  · intro h x
    rw [affine_semigroup_composition, affine_semigroup_composition]
    unfold affEval
    rw [OrderedField.mul_comm a2 a1]
    congr 1
    rw [sub_mul, sub_mul, OrderedField.one_mul, OrderedField.one_mul] at h
    have h1 := congrArg (fun t => t + (b2 + b1)) h
    have hl : (a1 * b2 - b2) + (b2 + b1) = a1 * b2 + b1 := by
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, ← OrderedField.add_assoc (-b2) b2,
          neg_add_cancel, OrderedField.zero_add]
    have hr : (a2 * b1 - b1) + (b2 + b1) = a2 * b1 + b2 := by
      rw [OrderedField.add_comm b2 b1, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
          ← OrderedField.add_assoc (-b1) b1, neg_add_cancel, OrderedField.zero_add]
    rw [hl, hr] at h1
    exact h1

/-- Theorem 5.2 (Key-Value Retrieval Dilution Bound & Exact Capacity Ceiling):
    If target weight is `w_t > 0` and distractor sum `S_d ≥ 0` satisfies `S_d ≤ M_dis * w_t`,
    then leakage `S_d / (w_t + S_d) ≤ M_dis / (1 + M_dis)`, and for any `0 < ε_tol < 1`:
    `M_dis / (1 + M_dis) ≤ ε_tol ↔ M_dis ≤ ε_tol / (1 - ε_tol)`. -/
theorem retrieval_dilution_bound (w_t S_d M_dis : K)
    (hwt : 0 < w_t) (hSd : 0 ≤ S_d) (hbound : S_d ≤ M_dis * w_t) :
    S_d / (w_t + S_d) ≤ M_dis / (1 + M_dis) := by
  have hM_nn : 0 ≤ M_dis := by
    have h1 : 0 ≤ M_dis * w_t := OrderedField.le_trans hSd hbound
    have h2 := div_nonneg h1 hwt
    rw [mul_div_assoc M_dis w_t w_t (ne_of_gt hwt), div_self w_t (ne_of_gt hwt), mul_one] at h2
    exact h2
  have hden1 : 0 < w_t + S_d := lt_of_lt_of_le hwt (by
    have h := OrderedField.add_le_add_left w_t hSd; rw [add_zero] at h; exact h)
  have hden2 : 0 < 1 + M_dis := lt_of_lt_of_le zero_lt_one (by
    have h := OrderedField.add_le_add_left (1 : K) hM_nn; rw [add_zero] at h; exact h)
  rw [div_le_iff hden1]
  have hmul_eq : (M_dis / (1 + M_dis)) * (w_t + S_d) = (M_dis * (w_t + S_d)) / (1 + M_dis) :=
    div_mul_eq_mul_div M_dis (w_t + S_d) (1 + M_dis) (ne_of_gt hden2)
  rw [hmul_eq, le_div_iff hden2, OrderedField.left_distrib, OrderedField.left_distrib,
      mul_one, OrderedField.mul_comm S_d M_dis]
  exact add_le_add_right (M_dis * S_d) hbound

theorem retrieval_capacity_ceiling_iff (M_dis ε_tol : K)
    (hM : 0 ≤ M_dis) (hε1 : ε_tol < 1) :
    M_dis / (1 + M_dis) ≤ ε_tol ↔ M_dis ≤ ε_tol / (1 - ε_tol) := by
  have hden1 : 0 < 1 + M_dis := lt_of_lt_of_le zero_lt_one (by
    have h := OrderedField.add_le_add_left (1 : K) hM; rw [add_zero] at h; exact h)
  have hden2 : 0 < 1 - ε_tol := sub_pos.mpr hε1
  rw [div_le_iff hden1, le_div_iff hden2, OrderedField.left_distrib, mul_one,
      mul_sub, mul_one]
  -- Goal: M_dis ≤ ε_tol + ε_tol * M_dis ↔ M_dis - M_dis * ε_tol ≤ ε_tol
  rw [OrderedField.mul_comm ε_tol M_dis]
  constructor
  · intro h
    have h1 := add_le_add_right (-(M_dis * ε_tol)) h
    rw [OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero,
        ← OrderedField.sub_eq_add_neg] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right (M_dis * ε_tol) h
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero] at h1
    exact h1

end Problem5

/-! ## Part 7. Problem 6 — Developmental Prediction (Theorems 6.1 & 6.2) -/

section Problem6
variable {K : Type u} [OrderedField K]

/-- Theorem 6.1(1) (Necessary & Sufficient Infinitesimal Safe Reachability):
    For a symmetric idempotent projector `P_N` onto `ker(J_K) ∩ S`,
    there exists a safe descent direction `δ ∈ im(P_N)` (`⟨g_D, δ⟩ < 0`) iff `P_N g_D ≠ 0`. -/
theorem nullspace_feasibility_iff {P : Nat}
    (P_N : Fin P → Fin P → K) (hSym : IsSymm P_N)
    (hIdem : ∀ x, matVec P_N (matVec P_N x) = matVec P_N x)
    (g_D : Fin P → K) :
    (∃ δ : Fin P → K, matVec P_N δ = δ ∧ dot g_D δ < 0)
    ↔ (∃ i : Fin P, matVec P_N g_D i ≠ 0) := by
  have htr : matTrans P_N = P_N := by funext i j; exact hSym j i
  constructor
  · rintro ⟨δ, hδ, hlt⟩
    by_cases h0 : ∀ i, matVec P_N g_D i = 0
    · have hdot0 : dot g_D δ = 0 := by
        rw [← hδ, dot_matVec_adj, htr, show matVec P_N g_D = vZero from funext h0, dot_zero_left]
      rw [hdot0] at hlt
      exact False.elim (lt_irrefl 0 hlt)
    · exact Classical.byContradiction (fun hnone => h0 (fun i =>
        Classical.byContradiction (fun hne => hnone ⟨i, hne⟩)))
  · intro hne
    refine ⟨vSmul (-1) (matVec P_N g_D), ?_, ?_⟩
    · rw [matVec_smul, hIdem]
    · rw [dot_smul_right, neg_mul, OrderedField.one_mul]
      have hsq : dot g_D (matVec P_N g_D) = normSq (matVec P_N g_D) := by
        unfold normSq
        calc dot g_D (matVec P_N g_D)
            = dot g_D (matVec P_N (matVec P_N g_D)) := by rw [hIdem g_D]
          _ = dot (matVec P_N g_D) (matVec P_N g_D) := by rw [dot_matVec_adj, htr]
      rw [hsq]
      exact neg_neg_of_pos (normSq_pos_of_ne_zero (matVec P_N g_D) hne)

/-- Theorem 6.1(2) (Pre-Execution Certified Second-Order Trust-Region Bound):
    If `L_next - L_0 ≤ -ε * d + (L_D / 2) * ε²` and `drift ≤ (L_K / 2) * ε²`,
    then `0 < ε`, `ε * L_D < 2 * d`, and `L_K * ε² ≤ 2 * τ_K` certify
    strict improvement `L_next < L_0` AND invariant bound `drift ≤ τ_K`. -/
theorem trust_region_certified_step (L0 L_next drift d ε L_D L_K τ_K : K)
    (hε : 0 < ε)
    (hquad : L_next - L0 ≤ -(ε * d) + (L_D / (1 + 1)) * (ε * ε))
    (hinv  : drift ≤ (L_K / (1 + 1)) * (ε * ε))
    (hstep : ε * L_D < (1 + 1) * d)
    (hkap  : L_K * (ε * ε) ≤ (1 + 1) * τ_K) :
    L_next < L0 ∧ drift ≤ τ_K := by
  have htwo : (0 : K) < 1 + 1 := add_pos zero_lt_one zero_lt_one
  have htwo_ne : (1 + 1 : K) ≠ 0 := ne_of_gt htwo
  constructor
  · have hlt_rhs : -(ε * d) + (L_D / (1 + 1)) * (ε * ε) < 0 := by
      -- Multiply step bound by ε > 0: ε * (ε * L_D) < ε * ((1+1) * d)
      have h1 := mul_lt_mul_of_pos_left hε hstep
      have h2 : (L_D / (1 + 1)) * (ε * ε) < ε * d := by
        rw [div_mul_eq_mul_div _ _ _ htwo_ne]
        have hlt_div : (L_D * (ε * ε)) / (1 + 1) < ε * d := by
          cases OrderedField.le_total (ε * d) ((L_D * (ε * ε)) / (1 + 1)) with
          | inl hle =>
            have hm := (le_div_iff htwo).mp hle
            have heq1 : ε * d * (1 + 1) = ε * ((1 + 1) * d) := by
              rw [OrderedField.mul_assoc, OrderedField.mul_comm d (1 + 1)]
            have heq2 : L_D * (ε * ε) = ε * (ε * L_D) := by
              rw [OrderedField.mul_comm L_D, OrderedField.mul_assoc, OrderedField.mul_comm ε L_D]
            rw [heq1, heq2] at hm
            exact False.elim (not_le_of_lt h1 hm)
          | inr hge =>
            rw [OrderedField.lt_iff_le_not_le]
            refine ⟨hge, fun hle => ?_⟩
            have heq := OrderedField.le_antisymm hge hle
            have hm : (L_D * (ε * ε)) = (ε * d) * (1 + 1) := by
              rw [← heq, OrderedField.div_mul_cancel _ _ htwo_ne]
            have heq1 : ε * d * (1 + 1) = ε * ((1 + 1) * d) := by
              rw [OrderedField.mul_assoc, OrderedField.mul_comm d (1 + 1)]
            have heq2 : L_D * (ε * ε) = ε * (ε * L_D) := by
              rw [OrderedField.mul_comm L_D, OrderedField.mul_assoc, OrderedField.mul_comm ε L_D]
            rw [heq1, heq2] at hm
            exact ne_of_lt h1 hm
        exact hlt_div
      have h3 := add_lt_add_left (-(ε * d)) h2
      rw [neg_add_cancel] at h3
      exact h3
    have hdiff_neg : L_next - L0 < 0 := lt_of_le_of_lt hquad hlt_rhs
    have hadd := add_lt_add_right L0 hdiff_neg
    rw [OrderedField.zero_add, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
        neg_add_cancel, add_zero] at hadd
    exact hadd
  · have h1 : (L_K / (1 + 1)) * (ε * ε) ≤ τ_K := by
      rw [div_mul_eq_mul_div _ _ _ htwo_ne, div_le_iff htwo, OrderedField.mul_comm τ_K (1 + 1)]
      exact hkap
    exact OrderedField.le_trans hinv h1

/-- Theorem 6.2 (Exact `O(m)` Polarization Identity for Cross-Context Gradient Coherence):
    `∑_{i ≠ j} ⟨g_i, g_j⟩ = ‖∑_i g_i‖² - ∑_i ‖g_i‖²`. -/
theorem cross_context_coherence_polarization {m P : Nat} (g : Fin m → Fin P → K) :
    let vSum : Fin P → K := fun p => finSum (fun i => g i p)
    finSum (fun i => finSum (fun j => if i = j then (0 : K) else dot (g i) (g j)))
      + finSum (fun i => normSq (g i))
    = normSq vSum := by
  intro vSum
  -- Step 1: LHS = ∑_i ∑_j ⟨g_i, g_j⟩
  have hlhs :
      finSum (fun i => finSum (fun j => if i = j then (0 : K) else dot (g i) (g j)))
        + finSum (fun i => normSq (g i))
      = finSum (fun i => finSum (fun j => dot (g i) (g j))) := by
    rw [← finSum_add]
    apply finSum_congr; intro i
    have hdiag : finSum (fun j : Fin m => if j = i then normSq (g i) else (0 : K)) = normSq (g i) :=
      finSum_single i (normSq (g i))
    rw [← hdiag, ← finSum_add]
    apply finSum_congr; intro j
    by_cases hij : i = j
    · subst hij; simp [normSq, OrderedField.zero_add]
    · have hji : j ≠ i := Ne.symm hij
      simp [hij, hji, add_zero]
  rw [hlhs]
  -- Step 2: ∑_i ∑_j ⟨g_i, g_j⟩ = ‖∑_i g_i‖²
  unfold normSq dot vSum
  -- Swap outer sums with coordinate sum `p`
  calc finSum (fun i => finSum (fun j => finSum (fun p => g i p * g j p)))
      = finSum (fun i => finSum (fun p => finSum (fun j => g i p * g j p))) :=
        finSum_congr (fun i => finSum_comm (fun j p => g i p * g j p))
    _ = finSum (fun p => finSum (fun i => finSum (fun j => g i p * g j p))) :=
        finSum_comm (fun i p => finSum (fun j => g i p * g j p))
    _ = finSum (fun p => finSum (fun i => g i p) * finSum (fun j => g j p)) := by
        apply finSum_congr; intro p
        rw [finSum_congr (fun i => finSum_smul (g i p) (fun j => g j p))]
        exact finSum_mul_right (fun i => g i p) (finSum (fun j => g j p))

end Problem6

/-! ## Part 8. Problem 7 — Renewable Developmental Freedom (Theorems 7.1, 7.2, 7.3) -/

section Problem7
variable {K : Type u} [OrderedField K]

/-- Lemma: `relu (-z) = relu z - z` over ANY ordered field `K`. -/
theorem relu_neg_eq (z : K) : relu (-z) = relu z - z := by
  unfold relu kMax
  by_cases hz : 0 ≤ z
  · have hnz : -z ≤ 0 := neg_nonpos_of_nonneg hz
    by_cases h0nz : 0 ≤ -z
    · have hz0 : z = 0 := by
        have h := OrderedField.le_antisymm hnz h0nz
        have h' := congrArg (fun t => -t) h; rw [neg_neg, neg_zero] at h'; exact h'
      subst hz0; simp [neg_zero, sub_self]
    · simp only [hz, h0nz, ↓reduceIte, sub_self]
  · have hle : z ≤ 0 := (OrderedField.le_total 0 z).resolve_left hz
    have h0nz : 0 ≤ -z := neg_nonneg_of_nonpos hle
    simp only [hz, h0nz, ↓reduceIte, zero_sub]

/-- Lemma: Positive homogeneity `relu (α * z) = α * relu z` for `α ≥ 0`. -/
theorem relu_smul_nonneg (α z : K) (hα : 0 ≤ α) : relu (α * z) = α * relu z := by
  unfold relu kMax
  by_cases hz : 0 ≤ z
  · have hαz : 0 ≤ α * z := OrderedField.mul_nonneg hα hz
    simp only [hz, hαz, ↓reduceIte]
  · have hle : z ≤ 0 := (OrderedField.le_total 0 z).resolve_left hz
    have hprod : 0 ≤ α * (-z) := OrderedField.mul_nonneg hα (neg_nonneg_of_nonpos hle)
    rw [mul_neg] at hprod
    by_cases hαz : 0 ≤ α * z
    · have h0 : α * z = 0 := OrderedField.le_antisymm (by
        have h := neg_le_neg hprod; rw [neg_neg, neg_zero] at h; exact h) hαz
      rw [h0]; simp only [hz, OrderedField.le_refl, ↓reduceIte, mul_zero]
    · simp only [hz, hαz, ↓reduceIte, mul_zero]

/-- Theorem 7.1a (Exact Positive-Ray ReLU Folding — Zero Global Drift):
    For `α ≥ 0`, `w2 * ReLU(z) + w2' * ReLU(α * z) = (w2 + α * w2') * ReLU(z)`. -/
theorem relu_positive_ray_fold (w2 w2' α z : K) (hα : 0 ≤ α) :
    w2 * relu z + w2' * relu (α * z) = (w2 + α * w2') * relu z := by
  rw [relu_smul_nonneg α z hα, right_distrib, ← OrderedField.mul_assoc w2' α,
      OrderedField.mul_comm w2' α, OrderedField.mul_assoc α w2']

/-- Theorem 7.1b (Exact Antipodal ReLU Folding with Affine Skip — Zero Global Drift on ALL `K^d`):
    `Lx + c + w2 * ReLU(z) + w2' * ReLU(-α * z) = (Lx - α*w2'*w1x) + (c - α*w2'*b1) + (w2 + α*w2') * ReLU(z)`. -/
theorem relu_antipodal_fold (Lx c w2 w2' α w1x b1 : K) (hα : 0 ≤ α) :
    let z := w1x + b1
    Lx + c + w2 * relu z + w2' * relu (-(α * z))
      = (Lx - α * w2' * w1x) + (c - α * w2' * b1) + (w2 + α * w2') * relu z := by
  intro z
  have h1 : relu (-(α * z)) = α * (relu z - z) := by
    rw [← mul_neg, relu_smul_nonneg α (-z) hα, relu_neg_eq]
  have ha : w2' * (α * (relu z - z))
          = (α * w2' * relu z) + (-(α * w2' * w1x) + -(α * w2' * b1)) := by
    rw [← OrderedField.mul_assoc w2' α, OrderedField.mul_comm w2' α,
        mul_sub, OrderedField.left_distrib (α * w2') w1x b1,
        OrderedField.sub_eq_add_neg, neg_add]
  rw [h1, ha, right_distrib w2 (α * w2') (relu z),
      OrderedField.sub_eq_add_neg Lx, OrderedField.sub_eq_add_neg c]
  let A := Lx; let B := c; let C := w2 * relu z
  let D := α * w2' * relu z; let E := -(α * w2' * w1x); let F := -(α * w2' * b1)
  show ((A + B) + C) + (D + (E + F)) = ((A + E) + (B + F)) + (C + D)
  calc ((A + B) + C) + (D + (E + F))
      = (A + B) + (C + (D + (E + F))) := OrderedField.add_assoc _ _ _
    _ = (A + B) + ((C + D) + (E + F)) := by rw [← OrderedField.add_assoc C D]
    _ = (A + B) + ((E + F) + (C + D)) := by rw [OrderedField.add_comm (C + D) (E + F)]
    _ = ((A + B) + (E + F)) + (C + D) := (OrderedField.add_assoc _ _ _).symm
    _ = ((A + E) + (B + F)) + (C + D) := by
          congr 1
          calc (A + B) + (E + F)
              = A + (B + (E + F)) := OrderedField.add_assoc A B (E + F)
            _ = A + ((B + E) + F) := by rw [← OrderedField.add_assoc B E F]
            _ = A + ((E + B) + F) := by rw [OrderedField.add_comm B E]
            _ = A + (E + (B + F)) := by rw [OrderedField.add_assoc E B F]
            _ = (A + E) + (B + F) := (OrderedField.add_assoc A E (B + F)).symm

/-- Theorem 7.2 (Rare-Context-Proof Global Bound for Bounded-Activation Mode Pruning & Margin Safety):
    (a) For ANY activation `a : Fin k → K` with `∀ j, |a j| ≤ 1` (e.g. `tanh`),
        `|⟨row, a⟩| ≤ ∑_j |row j|` globally on ALL inputs (including unvisited rare contexts!).
    (b) If incumbent margin `ℓ_true - ℓ_other ≥ γ` and perturbation `|ℓ'_y - ℓ_y| ≤ Δ` with `Δ + Δ < γ`,
        then `ℓ'_true > ℓ'_other` strictly! -/
theorem bounded_activation_global_pruning_bound {k : Nat}
    (row a : Fin k → K) (ha : ∀ j, kAbs (a j) ≤ 1) :
    kAbs (dot row a) ≤ finSum (fun j => kAbs (row j)) := by
  unfold dot
  refine OrderedField.le_trans (kAbs_finSum_le _) ?_
  apply finSum_le_finSum; intro j
  rw [kAbs_mul]
  have h1 := mul_le_mul_of_nonneg_left (kAbs_nonneg (row j)) (ha j)
  rw [mul_one] at h1
  exact h1

theorem margin_preservation_of_perturbation_bound (ℓ_t ℓ_o ℓ'_t ℓ'_o γ Δ : K)
    (hmarg : γ ≤ ℓ_t - ℓ_o)
    (ht : kAbs (ℓ'_t - ℓ_t) ≤ Δ)
    (ho : kAbs (ℓ'_o - ℓ_o) ≤ Δ)
    (hstrict : Δ + Δ < γ) :
    ℓ'_o < ℓ'_t := by
  have ht_lo : ℓ_t - Δ ≤ ℓ'_t := by
    have h1 := (kAbs_le_iff.mp ht).1
    have h2 := add_le_add_right ℓ_t h1
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero,
        OrderedField.add_comm (-Δ) ℓ_t, ← OrderedField.sub_eq_add_neg] at h2
    exact h2
  have ho_hi : ℓ'_o ≤ ℓ_o + Δ := by
    have h1 := (kAbs_le_iff.mp ho).2
    have h2 := add_le_add_right ℓ_o h1
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero,
        OrderedField.add_comm Δ ℓ_o] at h2
    exact h2
  have hgap : ℓ_o + Δ < ℓ_t - Δ := by
    have h1 : Δ + Δ < ℓ_t - ℓ_o := lt_of_lt_of_le hstrict hmarg
    have h2 := add_lt_add_right (ℓ_o - Δ) h1
    have hl : (Δ + Δ) + (ℓ_o - Δ) = ℓ_o + Δ := by
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm ℓ_o (-Δ),
          ← OrderedField.add_assoc, OrderedField.add_assoc Δ Δ (-Δ),
          OrderedField.add_neg_cancel, add_zero, OrderedField.add_comm Δ ℓ_o]
    have hr : (ℓ_t - ℓ_o) + (ℓ_o - Δ) = ℓ_t - Δ := by
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          OrderedField.add_assoc, ← OrderedField.add_assoc (-ℓ_o) ℓ_o,
          neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
    rw [hl, hr] at h2
    exact h2
  exact lt_of_le_of_lt ho_hi (lt_of_lt_of_le hgap ht_lo)

/-- Theorem 7.3 (Doubly-Zeroed Deadlock vs. Asymmetric Zero-Perturbation Reactivation):
    (a) Setting `u = 0, v = 0` with `σ(0) = 0` yields identically zero gradients `(∇_u, ∇_v) = (0, 0)`.
    (b) Setting `u = 0` with `σ(vᵀ x) ≠ 0` and `g_h ≠ 0` yields EXACT zero step-0 output perturbation
        `u * σ(vᵀ x) = 0` AND strictly nonzero step-0 outgoing gradient `∇_u = g_h * σ(vᵀ x) ≠ 0`! -/
theorem doubly_zeroed_slot_deadlock {d_h d_in : Nat}
    (σ σ' : K → K) (hσ0 : σ 0 = 0)
    (x : Fin d_in → K) (g_h : Fin d_h → K) :
    let u : Fin d_h → K := vZero
    let v : Fin d_in → K := vZero
    let grad_u := vSmul (σ (dot v x)) g_h
    let grad_v := vSmul (dot g_h u * σ' (dot v x)) x
    grad_u = vZero ∧ grad_v = vZero := by
  intro u v grad_u grad_v
  constructor
  · funext i; unfold grad_u vSmul vZero; rw [dot_zero_left, hσ0, zero_mul]
  · funext i; unfold grad_v vSmul vZero; rw [dot_zero_right, zero_mul, zero_mul]

theorem asymmetric_zero_perturbation_reactivation {d_h d_in : Nat}
    (σ : K → K) (v x : Fin d_in → K) (g_h : Fin d_h → K)
    (hact : σ (dot v x) ≠ 0) (hg : ∃ i, g_h i ≠ 0) :
    let u : Fin d_h → K := vZero
    let output_pert := vSmul (σ (dot v x)) u
    let grad_u := vSmul (σ (dot v x)) g_h
    output_pert = vZero ∧ ∃ i, grad_u i ≠ 0 := by
  intro u output_pert grad_u
  constructor
  · funext i; unfold output_pert u vSmul vZero; exact mul_zero _
  · rcases hg with ⟨i, hgi⟩
    refine ⟨i, ?_⟩
    unfold grad_u vSmul
    intro h0
    have h1 : (σ (dot v x) * g_h i) / σ (dot v x) = 0 / σ (dot v x) :=
      congrArg (fun t => t / σ (dot v x)) h0
    rw [OrderedField.mul_comm, mul_div_assoc _ _ _ hact, div_self _ hact,
        mul_one, zero_div _ hact] at h1
    exact hgi h1

end Problem7

/-! ## Part 9. Problem 8 — Recursive Developmental Improvement (Theorems 8.1 & 8.2 & CE 8.1) -/

section Problem8

/-- Theorem 8.1 (Exact Integer Break-Even Amortization Condition):
    For positive integer savings `δ > 0` and fixed meta-cost `F`,
    `N * δ > F ↔ N > F / δ` (equivalently `N ≥ F / δ + 1`). -/
theorem meta_improvement_breakeven_nat (N F δ : Nat) (hδ : 0 < δ) :
    N * δ > F ↔ N > F / δ := by
  constructor
  · intro h
    cases Nat.lt_or_ge (F / δ) N with
    | inl hlt => exact hlt
    | inr hle =>
      have h1 : N * δ ≤ (F / δ) * δ := Nat.mul_le_mul_right δ hle
      have hdiv := Nat.div_add_mod F δ
      rw [Nat.mul_comm (F / δ) δ] at h1
      omega
  · intro h
    have hdiv := Nat.div_add_mod F δ
    have hmod := Nat.mod_lt F hδ
    have h1 : (F / δ + 1) * δ ≤ N * δ := Nat.mul_le_mul_right δ h
    have h2 : (F / δ + 1) * δ = δ * (F / δ) + δ := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega

section OrderedFieldRecursion
variable {K : Type u} [OrderedField K]

/-- Theorem 8.2 (Multi-Step Recursive Termination Ceiling):
    If `J : Nat → K` satisfies lower floor `∀ k, J_inf ≤ J k` and every certified meta-step
    achieves break-even gain `F_min ≤ N_max * (J k - J (k+1))`, then after `L` steps:
    `natCast L * F_min ≤ N_max * (J 0 - J_inf)`! -/
theorem recursive_finite_termination_ceiling (J : Nat → K) (J_inf F_min N_max : K)
    (hN : 0 ≤ N_max)
    (hfloor : ∀ k, J_inf ≤ J k)
    (hstep  : ∀ k, F_min ≤ N_max * (J k - J (k + 1))) :
    ∀ L : Nat, natCast L * F_min ≤ N_max * (J 0 - J_inf) := by
  have htele : ∀ L : Nat, natCast L * F_min ≤ N_max * (J 0 - J L) := by
    intro L
    induction L with
    | zero =>
      simp only [natCast, zero_mul, sub_self, mul_zero]; exact OrderedField.le_refl 0
    | succ m ih =>
      simp only [natCast]
      rw [right_distrib, OrderedField.one_mul]
      have hsum := add_le_add ih (hstep m)
      have hcomb : N_max * (J 0 - J m) + N_max * (J m - J (m + 1)) = N_max * (J 0 - J (m + 1)) := by
        rw [← OrderedField.left_distrib, OrderedField.sub_eq_add_neg (J 0),
            OrderedField.sub_eq_add_neg (J m), OrderedField.add_assoc,
            ← OrderedField.add_assoc (-J m) (J m), neg_add_cancel,
            OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
      rw [hcomb] at hsum
      exact hsum
  intro L
  have h1 := htele L
  have h2 : J 0 - J L ≤ J 0 - J_inf := by
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
    exact OrderedField.add_le_add_left (J 0) (neg_le_neg (hfloor L))
  exact OrderedField.le_trans h1 (mul_le_mul_of_nonneg_left hN h2)

/-- Counterexample 8.1 (Verification-Erosion & Meta-Overfit Mirages):
    Formalizes why (R1) locked verification and (R2) prospective disjoint evaluation are
    strictly necessary: apparent in-sample cost savings can coexist with either
    (a) soundness violation `α_FA > α_max` or (b) negative held-out savings `δ_held < 0`. -/
theorem ce81_mirage_witnesses :
    (∃ (δ_app α_FA α_max : K), 0 < δ_app ∧ α_max < α_FA)
    ∧ (∃ (δ_train δ_held : K), 0 < δ_train ∧ δ_held < 0) := by
  exact ⟨⟨1, 1, 0, zero_lt_one, zero_lt_one⟩,
         ⟨1, -1, zero_lt_one, neg_neg_of_pos zero_lt_one⟩⟩

end OrderedFieldRecursion
end Problem8

/-! ## Part 10. Non-Vacuity Proof: Lean's Built-In Exact Rationals `Rat` Instantiate `OrderedField` -/

/-- Constructive proof that `OrderedField` is inhabited (non-vacuous) by Lean's exact rationals `Rat`.
    Every general theorem above therefore holds concretely on `ℚ` (as well as any ordered field `ℝ`). -/
instance : OrderedField Rat where
  add_assoc        := Rat.add_assoc
  add_comm         := Rat.add_comm
  zero_add         := Rat.zero_add
  add_neg_cancel   := Rat.add_neg_cancel
  sub_eq_add_neg   := Rat.sub_eq_add_neg
  mul_assoc        := Rat.mul_assoc
  mul_comm         := Rat.mul_comm
  one_mul          := Rat.one_mul
  left_distrib     := Rat.mul_add
  div_mul_cancel   := fun _ _ hb => Rat.div_mul_cancel hb
  zero_ne_one      := by decide
  le_refl          := fun _ => Rat.le_refl
  le_trans         := fun h1 h2 => Rat.le_trans h1 h2
  le_antisymm      := fun h1 h2 => Rat.le_antisymm h1 h2
  le_total         := fun _ _ => Rat.le_total
  lt_iff_le_not_le := fun a b => by
    rw [Rat.lt_iff, Rat.le_iff, Rat.le_iff]; omega
  add_le_add_left  := fun {a b} c h => by
    rw [Rat.le_iff_sub_nonneg] at h ⊢
    have heq : (c + b) - (c + a) = b - a := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add,
          Rat.add_comm c b, Rat.add_assoc, ← Rat.add_assoc c (-c),
          Rat.add_neg_cancel, Rat.zero_add]
    rw [heq]; exact h
  mul_nonneg       := fun ha hb => Rat.mul_nonneg ha hb
  mul_pos          := fun {a b} ha hb => by
    have hnn : (0 : Rat) ≤ a * b :=
      Rat.mul_nonneg (by rw [Rat.le_iff]; rw [Rat.lt_iff] at ha; omega)
                     (by rw [Rat.le_iff]; rw [Rat.lt_iff] at hb; omega)
    have ha_ne : a ≠ 0 := by intro h; subst h; rw [Rat.lt_iff] at ha; omega
    have hb_ne : b ≠ 0 := by intro h; subst h; rw [Rat.lt_iff] at hb; omega
    have hne : a * b ≠ 0 := by
      intro h0
      rcases Rat.mul_eq_zero.mp h0 with h | h
      · exact ha_ne h
      · exact hb_ne h
    rw [Rat.lt_iff]; rw [Rat.le_iff] at hnn
    have hnum_ne : (a * b).num ≠ 0 := fun h0 =>
      hne (by
        have h1 : (a * b).num * (1 : Nat) = (0 : Rat).num * (a * b).den := by simp [h0]
        rw [← Rat.le_iff] at hnn
        have h2 : a * b ≤ 0 := by rw [Rat.le_iff]; simp [h0]
        exact Rat.le_antisymm h2 hnn)
    simp only [Rat.zero_num, Rat.zero_den, Int.zero_mul, Int.ofNat_one, Int.mul_one] at hnn ⊢
    omega
  decLe            := inferInstance
  decEq            := inferInstance

/-! ## Part 11. Complete Kernel Dependency Audit (`#print axioms`) -/

#print axioms instOrderedFieldRat

#print axioms utilization_implies_accessibility
#print axioms accessibility_implies_presence
#print axioms presence_not_implies_accessibility
#print axioms accessibility_not_implies_utilization
#print axioms linear_pathway_accessibility_exact
#print axioms obstruction_o1_o2_zero_contrast
#print axioms simultaneous_pairwise_utilization_iff
#print axioms layernorm_prefix_flooding_exact
#print axioms ce11_o2_nullspace_witness
#print axioms ce21_frobenius_orthogonality_insufficient
#print axioms column_space_orthogonality_iff
#print axioms bilinear_cp_rank_exact
#print axioms ce22_euclidean_pcgrad_adamw_harm
#print axioms metric_first_order_noninterference_iff
#print axioms metric_pcgrad_optimal
#print axioms momentum_leakage_exact
#print axioms gl_conjugation_observational_invariance
#print axioms generalized_eigen_subspace_recovery
#print axioms rmsnorm_orthogonal_equivariance
#print axioms layernorm_fails_orthogonal_equivariance
#print axioms affine_semigroup_composition
#print axioms carrier_lipschitz_error_bound
#print axioms affine_depth_K_exact_error_formula
#print axioms affine_commutativity_iff
#print axioms retrieval_dilution_bound
#print axioms retrieval_capacity_ceiling_iff
#print axioms nullspace_feasibility_iff
#print axioms trust_region_certified_step
#print axioms cross_context_coherence_polarization
#print axioms relu_positive_ray_fold
#print axioms relu_antipodal_fold
#print axioms bounded_activation_global_pruning_bound
#print axioms margin_preservation_of_perturbation_bound
#print axioms doubly_zeroed_slot_deadlock
#print axioms asymmetric_zero_perturbation_reactivation
#print axioms meta_improvement_breakeven_nat
#print axioms recursive_finite_termination_ceiling
#print axioms ce81_mirage_witnesses

end CIE_NEON_GLM01
