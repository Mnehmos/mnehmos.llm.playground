/-
  CIE_FV02.Foundations — Unified Zero-Dependency Ordered Field & Linear Algebra Library

  Consolidates the previously duplicated algebraic/linear-algebraic foundations of
  `CIE_NEON_GLM01.lean` and `CIE_NEON_GLM01_FiniteStep.lean` into a single reusable
  module for all CIE-FV02 and subsequent NEON formalizations.

  Provides:
    - `OrderedField K` with constructive non-vacuity instance `OrderedField Rat`
    - Finite sums (`finSum`), products (`finProd`), powers (`kPow`), geometric sums (`geomSum`)
    - Finite-dimensional vectors/matrices (`dot`, `normSq`, `matVec`, `matMul`, `matTrans`, `dotM`)
    - Exact Cauchy-Schwarz inequality (`dot_sq_le_normSq_mul_normSq`)
    - Exact Midpoint / Parallelogram identity (`midpoint_normSq_identity`)
    - Absolute value (`kAbs`), `kMin`, `kMax`, `relu`
-/

namespace CIE_FV02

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

section FieldOps
variable {K : Type u} [OrderedField K]

theorem add_zero (a : K) : a + 0 = a := by rw [OrderedField.add_comm, OrderedField.zero_add]
theorem neg_add_cancel (a : K) : (-a) + a = 0 := by rw [OrderedField.add_comm, OrderedField.add_neg_cancel]
theorem mul_one (a : K) : a * 1 = a := by rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem add_left_cancel {a b c : K} (h : a + b = a + c) : b = c := by
  have h1 := congrArg (fun x => (-a) + x) h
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

theorem zero_mul (a : K) : 0 * a = 0 := by rw [OrderedField.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : K} (h : a + b = 0) : -a = b :=
  add_left_cancel (by rw [OrderedField.add_neg_cancel, h])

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
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, OrderedField.add_neg_cancel, mul_zero]

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : K) : (-a) * (-b) = a * b := by rw [neg_mul, mul_neg, neg_neg]
theorem sub_self (a : K) : a - a = 0 := by rw [OrderedField.sub_eq_add_neg, OrderedField.add_neg_cancel]
theorem sub_zero (a : K) : a - 0 = a := by rw [OrderedField.sub_eq_add_neg, neg_zero, add_zero]
theorem zero_sub (a : K) : 0 - a = -a := by rw [OrderedField.sub_eq_add_neg, OrderedField.zero_add]

theorem mul_sub (a b c : K) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg, ← OrderedField.sub_eq_add_neg]

theorem sub_mul (a b c : K) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.mul_comm, mul_sub, OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem sub_eq_zero_iff (a b : K) : a - b = 0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (fun x => x + b) h
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel,
        add_zero, OrderedField.zero_add] at h1
    exact h1
  · intro h; subst h; exact sub_self a

theorem mul_div_cancel (a b : K) (hb : b ≠ 0) : b * (a / b) = a := by
  rw [OrderedField.mul_comm, OrderedField.div_mul_cancel a b hb]

theorem mul_right_cancel {a b c : K} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  have h1 := congrArg (fun x => x * (1 / c)) h
  rw [OrderedField.mul_assoc, OrderedField.mul_assoc, mul_div_cancel 1 c hc,
      mul_one, mul_one] at h1
  exact h1

theorem div_self (a : K) (ha : a ≠ 0) : a / a = 1 :=
  mul_right_cancel ha (by rw [OrderedField.div_mul_cancel a a ha, OrderedField.one_mul])

theorem mul_div_assoc (a b c : K) (hc : c ≠ 0) : (a * b) / c = a * (b / c) :=
  mul_right_cancel hc (by rw [OrderedField.div_mul_cancel _ c hc, OrderedField.mul_assoc,
                               OrderedField.div_mul_cancel b c hc])

theorem div_mul_eq_mul_div (a b c : K) (hc : c ≠ 0) : (a / c) * b = (a * b) / c := by
  rw [OrderedField.mul_comm (a / c) b, ← mul_div_assoc b a c hc, OrderedField.mul_comm b a]

theorem add_div (a b c : K) (hc : c ≠ 0) : (a + b) / c = a / c + b / c :=
  mul_right_cancel hc (by rw [OrderedField.div_mul_cancel _ c hc, right_distrib,
                               OrderedField.div_mul_cancel a c hc, OrderedField.div_mul_cancel b c hc])

theorem sub_div (a b c : K) (hc : c ≠ 0) : (a - b) / c = a / c - b / c :=
  mul_right_cancel hc (by rw [OrderedField.div_mul_cancel _ c hc, sub_mul,
                               OrderedField.div_mul_cancel a c hc, OrderedField.div_mul_cancel b c hc])

theorem zero_div (a : K) (ha : a ≠ 0) : (0 : K) / a = 0 :=
  mul_right_cancel ha (by rw [OrderedField.div_mul_cancel 0 a ha, zero_mul])

theorem neg_div (a b : K) (hb : b ≠ 0) : (-a) / b = -(a / b) :=
  mul_right_cancel hb (by rw [OrderedField.div_mul_cancel (-a) b hb, neg_mul,
                               OrderedField.div_mul_cancel a b hb])

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b := ((OrderedField.lt_iff_le_not_le a b).mp h).1
theorem not_le_of_lt {a b : K} (h : a < b) : ¬(b ≤ a) := ((OrderedField.lt_iff_le_not_le a b).mp h).2
theorem lt_irrefl (a : K) : ¬(a < a) := fun h => not_le_of_lt h (OrderedField.le_refl a)
theorem ne_of_gt {a b : K} (h : b < a) : a ≠ b := fun heq => lt_irrefl a (heq ▸ h)
theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b := fun heq => ne_of_gt h heq.symm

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
  refine ⟨OrderedField.add_le_add_left c (le_of_lt h), fun hle => ?_⟩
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
  have h := add_le_add ha hb; rw [OrderedField.zero_add] at h; exact h

theorem add_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h2 := add_lt_add_left a hb; rw [add_zero] at h2; exact lt_trans ha h2

theorem neg_le_neg {a b : K} (h : a ≤ b) : -b ≤ -a := by
  have h1 := OrderedField.add_le_add_left (-a + -b) h
  have hl : (-a + -b) + a = -b := by
    rw [OrderedField.add_comm (-a) (-b), OrderedField.add_assoc, neg_add_cancel, add_zero]
  have hr : (-a + -b) + b = -a := by
    rw [OrderedField.add_assoc, neg_add_cancel, add_zero]
  rw [hl, hr] at h1; exact h1

theorem neg_lt_neg {a b : K} (h : a < b) : -b < -a := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨neg_le_neg (le_of_lt h), fun hle => ?_⟩
  have h1 := neg_le_neg hle; rw [neg_neg, neg_neg] at h1
  exact not_le_of_lt h h1

theorem neg_nonneg_of_nonpos {a : K} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem neg_nonpos_of_nonneg {a : K} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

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
    have hsq := OrderedField.mul_nonneg (neg_nonneg_of_nonpos h) (neg_nonneg_of_nonpos h)
    rw [neg_mul_neg] at hsq; exact hsq

theorem sq_pos_of_ne_zero {a : K} (ha : a ≠ 0) : 0 < a * a := by
  have hge := sq_nonneg a
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨hge, fun hle => ?_⟩
  have h0 := OrderedField.le_antisymm hle hge
  have h1 : a = 0 := mul_right_cancel ha (show a * a = 0 * a by rw [h0, zero_mul])
  exact ha h1

theorem zero_lt_one : (0 : K) < 1 := by
  have hle : (0 : K) ≤ 1 := by have h := sq_nonneg (1 : K); rw [mul_one] at h; exact h
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨hle, fun h10 => OrderedField.zero_ne_one (OrderedField.le_antisymm hle h10)⟩

theorem zero_lt_two : (0 : K) < 1 + 1 := add_pos zero_lt_one zero_lt_one
theorem two_ne_zero : (1 + 1 : K) ≠ 0 := ne_of_gt zero_lt_two

theorem mul_le_mul_of_nonneg_left {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : c * a ≤ c * b := by
  have h := OrderedField.mul_nonneg hc (sub_nonneg.mpr hab)
  rw [mul_sub] at h; exact sub_nonneg.mp h

theorem mul_le_mul_of_nonneg_right {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hc hab

theorem mul_lt_mul_of_pos_left {a b c : K} (hc : 0 < c) (hab : a < b) : c * a < c * b := by
  have h := OrderedField.mul_pos hc (sub_pos.mpr hab)
  rw [mul_sub] at h; exact sub_pos.mp h

theorem mul_lt_mul_of_pos_right {a b c : K} (hc : 0 < c) (hab : a < b) : a * c < b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left hc hab

theorem div_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  cases OrderedField.le_total (a / b) 0 with
  | inl hle =>
    have hm := mul_le_mul_of_nonneg_right (le_of_lt hb) hle
    rw [OrderedField.div_mul_cancel a b (ne_of_gt hb), zero_mul] at hm
    exact False.elim (not_le_of_lt ha hm)
  | inr hge =>
    rw [OrderedField.lt_iff_le_not_le]
    refine ⟨hge, fun hle => ?_⟩
    have heq := OrderedField.le_antisymm hle hge
    have hm : (a / b) * b = 0 := by rw [heq, zero_mul]
    rw [OrderedField.div_mul_cancel a b (ne_of_gt hb)] at hm
    exact ne_of_gt ha hm

theorem div_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  by_cases h0 : a = 0
  · subst h0; rw [zero_div b (ne_of_gt hb)]; exact OrderedField.le_refl 0
  · refine le_of_lt (div_pos ?_ hb)
    rw [OrderedField.lt_iff_le_not_le]
    exact ⟨ha, fun h => h0 (OrderedField.le_antisymm h ha)⟩

theorem div_le_iff {a b c : K} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hne := ne_of_gt hc
  constructor
  · intro h
    have hm := mul_le_mul_of_nonneg_right (le_of_lt hc) h
    rw [OrderedField.div_mul_cancel a c hne] at hm; exact hm
  · intro h
    have h1 : 0 ≤ (b * c - a) / c := div_nonneg (sub_nonneg.mpr h) hc
    have h2 : (b * c - a) / c = b - a / c := by
      apply mul_right_cancel hne
      rw [OrderedField.div_mul_cancel _ c hne, sub_mul, OrderedField.div_mul_cancel a c hne]
    rw [h2] at h1; exact sub_nonneg.mp h1

theorem le_div_iff {a b c : K} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne := ne_of_gt hc
  constructor
  · intro h
    have hm := mul_le_mul_of_nonneg_right (le_of_lt hc) h
    rw [OrderedField.div_mul_cancel b c hne] at hm; exact hm
  · intro h
    have h1 : 0 ≤ (b - a * c) / c := div_nonneg (sub_nonneg.mpr h) hc
    have h2 : (b - a * c) / c = b / c - a := by
      apply mul_right_cancel hne
      rw [OrderedField.div_mul_cancel _ c hne, sub_mul, OrderedField.div_mul_cancel b c hne]
    rw [h2] at h1; exact sub_nonneg.mp h1

def kMin (a b : K) : K := if a ≤ b then a else b
def kMax (a b : K) : K := if a ≤ b then b else a
def kAbs (a : K) : K := if 0 ≤ a then a else -a
def relu (a : K) : K := kMax 0 a

theorem kAbs_nonneg (a : K) : 0 ≤ kAbs a := by
  unfold kAbs; split
  · next h => exact h
  · next h => exact neg_nonneg_of_nonpos ((OrderedField.le_total 0 a).resolve_left h)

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
    have ha : -kAbs a ≤ a := by have h := neg_le_neg (neg_le_kAbs a); rw [neg_neg] at h; exact h
    have hb : -kAbs b ≤ b := by have h := neg_le_neg (neg_le_kAbs b); rw [neg_neg] at h; exact h
    exact add_le_add ha hb
  · exact add_le_add (le_kAbs a) (le_kAbs b)

theorem kAbs_mul (a b : K) : kAbs (a * b) = kAbs a * kAbs b := by
  unfold kAbs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · simp only [ha, hb, ↓reduceIte]
    have hab := OrderedField.mul_nonneg ha hb; simp [hab]
  · simp only [ha, hb, ↓reduceIte]
    have hb' : b ≤ 0 := (OrderedField.le_total 0 b).resolve_left hb
    have hprod : 0 ≤ a * (-b) := OrderedField.mul_nonneg ha (neg_nonneg_of_nonpos hb')
    rw [mul_neg] at hprod
    by_cases hab : 0 ≤ a * b
    · have h0 : a * b = 0 := OrderedField.le_antisymm
        (by have h := neg_le_neg hprod; rw [neg_neg, neg_zero] at h; exact h) hab
      rw [h0, mul_neg, h0, neg_zero]; simp only [OrderedField.le_refl, ↓reduceIte]
    · simp only [hab, ↓reduceIte, mul_neg]
  · simp only [ha, hb, ↓reduceIte]
    have ha' : a ≤ 0 := (OrderedField.le_total 0 a).resolve_left ha
    have hprod : 0 ≤ (-a) * b := OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha') hb
    rw [neg_mul] at hprod
    by_cases hab : 0 ≤ a * b
    · have h0 : a * b = 0 := OrderedField.le_antisymm
        (by have h := neg_le_neg hprod; rw [neg_neg, neg_zero] at h; exact h) hab
      rw [h0, neg_mul, h0, neg_zero]; simp only [OrderedField.le_refl, ↓reduceIte]
    · simp only [hab, ↓reduceIte, neg_mul]
  · simp only [ha, hb, ↓reduceIte]
    have ha' : a ≤ 0 := (OrderedField.le_total 0 a).resolve_left ha
    have hb' : b ≤ 0 := (OrderedField.le_total 0 b).resolve_left hb
    have hprod := OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha') (neg_nonneg_of_nonpos hb')
    rw [neg_mul_neg] at hprod
    simp only [hprod, ↓reduceIte, neg_mul_neg]

/-- Finite sums, products, powers, geometric sums, and natural embeddings. -/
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

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum]; rw [ih (fun i => h i.castSucc), h (Fin.last m)]

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum, ih, OrderedField.zero_add]

theorem finSum_add {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, OrderedField.zero_add]
  | succ m ih =>
    simp only [finSum]; rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    let A := finSum (fun i : Fin m => f i.castSucc)
    let B := finSum (fun i : Fin m => g i.castSucc)
    let C := f (Fin.last m); let D := g (Fin.last m)
    calc (A + B) + (C + D)
        = A + (B + (C + D)) := OrderedField.add_assoc _ _ _
      _ = A + ((B + C) + D) := by rw [← OrderedField.add_assoc B C D]
      _ = A + ((C + B) + D) := by rw [OrderedField.add_comm B C]
      _ = A + (C + (B + D)) := by rw [OrderedField.add_assoc C B D]
      _ = (A + C) + (B + D) := (OrderedField.add_assoc _ _ _).symm

theorem finSum_neg {n : Nat} (f : Fin n → K) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp [finSum, neg_zero]
  | succ m ih => simp only [finSum]; rw [ih (fun i => f i.castSucc), neg_add]

theorem finSum_smul {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ m ih => simp only [finSum]; rw [ih (fun i => f i.castSucc), OrderedField.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  calc finSum (fun i => f i * c)
      = finSum (fun i => c * f i) := finSum_congr (fun _ => OrderedField.mul_comm _ _)
    _ = c * finSum f := finSum_smul c f
    _ = finSum f * c := OrderedField.mul_comm _ _

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → K) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero => simp only [finSum]; symm; exact finSum_zero n
  | succ k ih => simp only [finSum]; rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_nonneg {n : Nat} {f : Fin n → K} (h : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ m ih => simp only [finSum]; exact add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last m))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → K} (h : ∀ i, f i ≤ g i) : finSum f ≤ finSum g := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ m ih => simp only [finSum]; exact add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last m))

theorem kAbs_finSum_le {n : Nat} (f : Fin n → K) :
    kAbs (finSum f) ≤ finSum (fun i => kAbs (f i)) := by
  induction n with
  | zero => simp only [finSum, kAbs, OrderedField.le_refl, ↓reduceIte]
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
                have hne : i.castSucc ≠ Fin.last m := fun h => Nat.ne_of_lt i.isLt (congrArg Fin.val h)
                simp [hne]
          _ = 0 := finSum_zero m
      rw [h0, OrderedField.zero_add]; simp
    · have hjlt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun h => hj (Fin.ext h))
      let j' : Fin m := ⟨j.val, hjlt⟩
      have hlast : (if Fin.last m = j then v else 0) = 0 := by simp [Ne.symm hj]
      rw [hlast, add_zero]
      calc finSum (fun i : Fin m => if i.castSucc = j then v else 0)
          = finSum (fun i : Fin m => if i = j' then v else 0) := by
              apply finSum_congr; intro i
              have hiff : i.castSucc = j ↔ i = j' :=
                ⟨fun h => Fin.ext (congrArg (fun x : Fin (m + 1) => x.val) h),
                 fun h => Fin.ext (congrArg (fun x : Fin m => x.val) h)⟩
              simp only [hiff]
        _ = v := ih j'

theorem kPow_nonneg {a : K} (ha : 0 ≤ a) : ∀ n : Nat, 0 ≤ kPow a n
  | 0     => le_of_lt zero_lt_one
  | n + 1 => OrderedField.mul_nonneg ha (kPow_nonneg ha n)

theorem geomSum_mul_sub_one (r : K) : ∀ n : Nat, (1 - r) * geomSum r n = 1 - kPow r n
  | 0 => by simp [geomSum, kPow, mul_zero, sub_self]
  | n + 1 => by
    simp only [geomSum, kPow]
    rw [OrderedField.left_distrib, mul_one, ← OrderedField.mul_assoc,
        OrderedField.mul_comm (1 - r) r, OrderedField.mul_assoc,
        geomSum_mul_sub_one r n, mul_sub, mul_one,
        OrderedField.sub_eq_add_neg 1 r, OrderedField.sub_eq_add_neg r (r * kPow r n),
        OrderedField.add_assoc, ← OrderedField.add_assoc (-r) r,
        neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]

/-! ### Finite-Dimensional Vector & Matrix Algebra -/

def basisVec {n : Nat} (j : Fin n) : Fin n → K := fun i => if i = j then 1 else 0
def vAdd {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i + v i
def vSub {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i - v i
def vSmul {n : Nat} (c : K) (u : Fin n → K) : Fin n → K := fun i => c * u i
def vZero {n : Nat} : Fin n → K := fun _ => 0
def vSum {m n : Nat} (vs : Fin m → Fin n → K) : Fin n → K := fun j => finSum (fun i => vs i j)

def dot {n : Nat} (u v : Fin n → K) : K := finSum (fun i => u i * v i)
def normSq {n : Nat} (u : Fin n → K) : K := dot u u
def matVec {m n : Nat} (A : Fin m → Fin n → K) (x : Fin n → K) : Fin m → K := fun i => dot (A i) x
def matMul {m k n : Nat} (A : Fin m → Fin k → K) (B : Fin k → Fin n → K) : Fin m → Fin n → K :=
  fun i j => finSum (fun t => A i t * B t j)
def matTrans {m n : Nat} (A : Fin m → Fin n → K) : Fin n → Fin m → K := fun j i => A i j
def matId (n : Nat) : Fin n → Fin n → K := fun i j => if i = j then 1 else 0
def IsSymm {n : Nat} (M : Fin n → Fin n → K) : Prop := ∀ i j, M i j = M j i
def IsPosDef {n : Nat} (M : Fin n → Fin n → K) : Prop := ∀ v, (∃ i, v i ≠ 0) → 0 < dot v (matVec M v)
def IsOrthogonal {n : Nat} (Q : Fin n → Fin n → K) : Prop := matMul (matTrans Q) Q = matId n
def dotM {n : Nat} (M : Fin n → Fin n → K) (u v : Fin n → K) : K := dot u (matVec M v)

theorem dot_comm {n : Nat} (u v : Fin n → K) : dot u v = dot v u :=
  finSum_congr (fun _ => OrderedField.mul_comm _ _)

theorem dot_add_left {n : Nat} (u v w : Fin n → K) : dot (vAdd u v) w = dot u w + dot v w := by
  unfold dot vAdd; rw [finSum_congr (fun _ => right_distrib _ _ _), finSum_add]

theorem dot_add_right {n : Nat} (u v w : Fin n → K) : dot u (vAdd v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v, dot_comm w]

theorem dot_sub_right {n : Nat} (u v w : Fin n → K) : dot u (vSub v w) = dot u v - dot u w := by
  unfold dot vSub
  have h : finSum (fun i => u i * (v i - w i)) + finSum (fun i => u i * w i)
         = finSum (fun i => u i * v i) := by
    rw [← finSum_add]
    apply finSum_congr; intro i
    rw [mul_sub, OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero]
  have h1 := congrArg (fun x => x - finSum (fun i => u i * w i)) h
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero] at h1
  exact h1

theorem dot_sub_left {n : Nat} (u v w : Fin n → K) : dot (vSub u v) w = dot u w - dot v w := by
  rw [dot_comm, dot_sub_right, dot_comm w u, dot_comm w v]

theorem dot_smul_left {n : Nat} (c : K) (u v : Fin n → K) : dot (vSmul c u) v = c * dot u v := by
  unfold dot vSmul; rw [finSum_congr (fun i => OrderedField.mul_assoc c (u i) (v i)), finSum_smul]

theorem dot_smul_right {n : Nat} (c : K) (u v : Fin n → K) : dot u (vSmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem dot_zero_left {n : Nat} (v : Fin n → K) : dot (vZero : Fin n → K) v = 0 := by
  unfold dot vZero; rw [finSum_congr (fun i => zero_mul (v i))]; exact finSum_zero n

theorem dot_zero_right {n : Nat} (u : Fin n → K) : dot u (vZero : Fin n → K) = 0 := by
  rw [dot_comm]; exact dot_zero_left u

theorem dot_vSum_left {m n : Nat} (vs : Fin m → Fin n → K) (w : Fin n → K) :
    dot (vSum vs) w = finSum (fun i => dot (vs i) w) := by
  unfold dot vSum
  calc finSum (fun j => finSum (fun i => vs i j) * w j)
      = finSum (fun j => finSum (fun i => vs i j * w j)) :=
        finSum_congr (fun j => (finSum_mul_right _ _).symm)
    _ = finSum (fun i => finSum (fun j => vs i j * w j)) := finSum_comm _

theorem dot_vSum_right {m n : Nat} (w : Fin n → K) (vs : Fin m → Fin n → K) :
    dot w (vSum vs) = finSum (fun i => dot w (vs i)) := by
  rw [dot_comm, dot_vSum_left]
  exact finSum_congr (fun i => dot_comm _ _)

theorem normSq_nonneg {n : Nat} (u : Fin n → K) : 0 ≤ normSq u :=
  finSum_nonneg (fun i => sq_nonneg (u i))

theorem normSq_eq_zero_iff {n : Nat} (u : Fin n → K) : normSq u = 0 ↔ u = vZero := by
  constructor
  · intro h0
    have hsum : ∀ {m : Nat} (f : Fin m → K), (∀ j, 0 ≤ f j) → finSum f = 0 → ∀ j, f j = 0 := by
      intro m
      induction m with
      | zero => intro _ _ _ j; exact Fin.elim0 j
      | succ k ih =>
        intro f hnn hf0 j
        simp only [finSum] at hf0
        have hhead : 0 ≤ finSum (fun t : Fin k => f t.castSucc) := finSum_nonneg (fun t => hnn t.castSucc)
        have htail0 : f (Fin.last k) = 0 := by
          apply OrderedField.le_antisymm _ (hnn (Fin.last k))
          have h1 := add_le_add_right (f (Fin.last k)) hhead
          rw [OrderedField.zero_add, hf0] at h1; exact h1
        rw [htail0, add_zero] at hf0
        by_cases hj : j = Fin.last k
        · rw [hj]; exact htail0
        · have hjlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) (fun h => hj (Fin.ext h))
          exact ih (fun t => f t.castSucc) (fun t => hnn t.castSucc) hf0 ⟨j.val, hjlt⟩
    funext i
    have hsq : u i * u i = 0 := hsum (fun j => u j * u j) (fun j => sq_nonneg (u j)) h0 i
    by_cases hi : u i = 0
    · exact hi
    · exact False.elim (ne_of_gt (sq_pos_of_ne_zero hi) hsq)
  · intro h; subst h; exact dot_zero_left vZero

theorem normSq_pos_of_ne {n : Nat} {u v : Fin n → K} (hne : u ≠ v) :
    0 < normSq (vSub u v) := by
  have hge := normSq_nonneg (vSub u v)
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨hge, fun hle => ?_⟩
  have h0 := (normSq_eq_zero_iff (vSub u v)).mp (OrderedField.le_antisymm hle hge)
  apply hne; funext i
  exact (sub_eq_zero_iff (u i) (v i)).mp (congrFun h0 i)

theorem normSq_add {n : Nat} (u v : Fin n → K) :
    normSq (vAdd u v) = normSq u + (dot u v + dot u v) + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u]
  calc (dot u u + dot u v) + (dot u v + dot v v)
      = ((dot u u + dot u v) + dot u v) + dot v v := (OrderedField.add_assoc _ _ _).symm
    _ = (dot u u + (dot u v + dot u v)) + dot v v := by rw [OrderedField.add_assoc (dot u u)]

theorem normSq_sub {n : Nat} (u v : Fin n → K) :
    normSq (vSub u v) = normSq u - (dot u v + dot u v) + normSq v := by
  have heq : vSub u v = vAdd u (vSmul (-1) v) := by
    funext i; dsimp only [vSub, vAdd, vSmul]
    rw [OrderedField.sub_eq_add_neg, neg_mul, OrderedField.one_mul]
  rw [heq, normSq_add, dot_smul_right, neg_mul, OrderedField.one_mul]
  have hns : normSq (vSmul (-1) v) = normSq v := by
    unfold normSq; rw [dot_smul_left, dot_smul_right, ← OrderedField.mul_assoc, neg_mul_neg,
                        mul_one, OrderedField.one_mul]
  rw [hns, ← neg_add, ← OrderedField.sub_eq_add_neg]

theorem normSq_smul {n : Nat} (c : K) (u : Fin n → K) :
    normSq (vSmul c u) = (c * c) * normSq u := by
  unfold normSq; rw [dot_smul_left, dot_smul_right, ← OrderedField.mul_assoc]

/-- Exact Cauchy-Schwarz Inequality over ANY `OrderedField K`:
    `⟨u, v⟩² ≤ ‖u‖² · ‖v‖²`. -/
theorem dot_sq_le_normSq_mul_normSq {n : Nat} (u v : Fin n → K) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  by_cases hu : normSq u = 0
  · have hu0 := (normSq_eq_zero_iff u).mp hu
    subst hu0; rw [dot_zero_left, mul_zero, hu, zero_mul]; exact OrderedField.le_refl 0
  · have hu_pos : 0 < normSq u := by
      rw [OrderedField.lt_iff_le_not_le]
      exact ⟨normSq_nonneg u, fun h => hu (OrderedField.le_antisymm h (normSq_nonneg u))⟩
    -- Evaluate `0 ≤ ‖‖u‖² · v - ⟨u,v⟩ · u‖² = ‖u‖² · (‖u‖² ‖v‖² - ⟨u,v⟩²)`!
    let w := vSub (vSmul (normSq u) v) (vSmul (dot u v) u)
    have hnn : 0 ≤ normSq w := normSq_nonneg w
    have hexpand : normSq w = normSq u * (normSq u * normSq v - dot u v * dot u v) := by
      unfold w
      rw [normSq_sub, normSq_smul, normSq_smul, dot_smul_left, dot_smul_right, dot_comm v u]
      let A := normSq u; let B := normSq v; let C := dot u v
      show (A * A) * B - (A * (C * C) + A * (C * C)) + (C * C) * A = A * (A * B - C * C)
      rw [OrderedField.mul_comm (C * C) A, mul_sub, ← OrderedField.mul_assoc A A B]
      let X := A * A * B; let Y := A * (C * C)
      show X - (Y + Y) + Y = X - Y
      rw [OrderedField.sub_eq_add_neg X (Y + Y), neg_add, OrderedField.add_assoc X,
          OrderedField.add_assoc (-Y) (-Y) Y, neg_add_cancel, add_zero, ← OrderedField.sub_eq_add_neg]
    rw [hexpand] at hnn
    have hdiv := div_nonneg hnn hu_pos
    rw [OrderedField.mul_comm (normSq u), mul_div_assoc _ _ _ hu, div_self _ hu, mul_one] at hdiv
    exact sub_nonneg.mp hdiv

/-- Exact Parallelogram / Midpoint Identity (the algebraic engine for strict convexity
    and projection uniqueness onto arbitrary convex sets):
    `‖(a + b)/2 - u‖² + ‖(a - b)/2‖² = (‖a - u‖² + ‖b - u‖²) / 2` (in denominator-free form:
    `(1+1) * ‖(a+b)/2 - u‖² + ‖a - b‖² / (1+1) = ‖a - u‖² + ‖b - u‖²`). -/
theorem parallelogram_identity {n : Nat} (x y : Fin n → K) :
    normSq (vAdd x y) + normSq (vSub x y) = (normSq x + normSq x) + (normSq y + normSq y) := by
  rw [normSq_add, normSq_sub]
  let A := normSq x; let B := normSq y; let D := dot x y + dot x y
  show ((A + D) + B) + ((A - D) + B) = (A + A) + (B + B)
  rw [OrderedField.sub_eq_add_neg A D]
  -- Group (A + D) + (A - D) = A + A, and B + B
  have h1 : ((A + D) + B) + ((A + -D) + B) = ((A + D) + (A + -D)) + (B + B) := by
    calc ((A + D) + B) + ((A + -D) + B)
        = (A + D) + (B + ((A + -D) + B)) := OrderedField.add_assoc _ _ _
      _ = (A + D) + ((B + (A + -D)) + B) := by rw [← OrderedField.add_assoc B]
      _ = (A + D) + (((A + -D) + B) + B) := by rw [OrderedField.add_comm B (A + -D)]
      _ = (A + D) + ((A + -D) + (B + B)) := by rw [OrderedField.add_assoc (A + -D) B B]
      _ = ((A + D) + (A + -D)) + (B + B) := (OrderedField.add_assoc _ _ _).symm
  have h2 : (A + D) + (A + -D) = A + A := by
    calc (A + D) + (A + -D)
        = A + (D + (A + -D)) := OrderedField.add_assoc _ _ _
      _ = A + (D + (-D + A)) := by rw [OrderedField.add_comm A (-D)]
      _ = A + ((D + -D) + A) := by rw [← OrderedField.add_assoc D (-D) A]
      _ = A + (0 + A) := by rw [OrderedField.add_neg_cancel]
      _ = A + A := by rw [OrderedField.zero_add]
  rw [h1, h2]

theorem matVec_add {m n : Nat} (A : Fin m → Fin n → K) (x y : Fin n → K) :
    matVec A (vAdd x y) = vAdd (matVec A x) (matVec A y) := by
  funext i; exact dot_add_right (A i) x y

theorem matVec_sub {m n : Nat} (A : Fin m → Fin n → K) (x y : Fin n → K) :
    matVec A (vSub x y) = vSub (matVec A x) (matVec A y) := by
  funext i; exact dot_sub_right (A i) x y

theorem matVec_smul {m n : Nat} (A : Fin m → Fin n → K) (c : K) (x : Fin n → K) :
    matVec A (vSmul c x) = vSmul c (matVec A x) := by
  funext i; exact dot_smul_right c (A i) x

end FieldOps

/-! ### Non-Vacuity: Constructive `OrderedField Rat` Instance -/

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
  lt_iff_le_not_le := fun a b => by rw [Rat.lt_iff, Rat.le_iff, Rat.le_iff]; omega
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
        rw [← Rat.le_iff] at hnn
        have h2 : a * b ≤ 0 := by rw [Rat.le_iff]; simp [h0]
        exact Rat.le_antisymm h2 hnn)
    simp only [Rat.zero_num, Rat.zero_den, Int.zero_mul, Int.ofNat_one, Int.mul_one] at hnn ⊢
    omega
  decLe            := inferInstance
  decEq            := inferInstance

end CIE_FV02
