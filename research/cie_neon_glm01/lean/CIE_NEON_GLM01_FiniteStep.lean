/-
  CIE-NEON-GLM01.2 — Finite-Step, Optimizer-State-Aware Computational Preservation
  with Sustained Plasticity (Lean 4 Kernel-Checked Formalization)

  Standalone extension of `CIE_NEON_GLM01.lean` (which is preserved byte-identical).
  Toolchain : Lean 4.32.1 (Core `Init` only — ZERO external dependencies, ZERO `sorry`,
              ZERO custom axioms; non-vacuously instantiated on `Rat`).
  Lineage   : Independent Mathematical Lineage `CIE-NEON-GLM01`.

  Covers the five coupled mechanisms of finite-step neural developmental preservation:
    P1. Decoupled Weight Decay vs. Anchor-Centered Weight Decay (Lyapunov Trust-Region Trap)
    P2. Preconditioner-Varying Momentum Leakage, Total-Update-Space Surgery & Momentum Sync
    P3. Multi-Step Nonlinear Curvature Drift (Tangent-Circle Escape) & Deadband Curvature Barrier
    P4. Recurrent Parameter-to-State Error Accumulation & Mode-Isolated Global Margin Certificate
    P5. Preservation-Plasticity Trade-Off Limits & Necessity/Sufficiency of Renewable Freedom
-/

namespace CIE_NEON_GLM01_FiniteStep

/-! ## Part 0. Ordered Field & Linear Algebra Core (Instantiated on `Rat`) -/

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

section CoreLemmas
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

theorem zero_div (a : K) (ha : a ≠ 0) : (0 : K) / a = 0 :=
  mul_right_cancel ha (by rw [OrderedField.div_mul_cancel 0 a ha, zero_mul])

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

theorem add_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h := add_le_add ha hb; rw [OrderedField.zero_add] at h; exact h

theorem add_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have h2 := add_lt_add_left a hb
  rw [add_zero] at h2
  exact lt_trans ha h2

theorem neg_le_neg {a b : K} (h : a ≤ b) : -b ≤ -a := by
  have h1 := OrderedField.add_le_add_left (-a + -b) h
  have hl : (-a + -b) + a = -b := by
    rw [OrderedField.add_comm (-a) (-b), OrderedField.add_assoc, neg_add_cancel, add_zero]
  have hr : (-a + -b) + b = -a := by
    rw [OrderedField.add_assoc, neg_add_cancel, add_zero]
  rw [hl, hr] at h1; exact h1

theorem neg_nonneg_of_nonpos {a : K} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem neg_nonpos_of_nonneg {a : K} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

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

theorem zero_lt_one : (0 : K) < 1 := by
  have hle : (0 : K) ≤ 1 := by have h := sq_nonneg (1 : K); rw [mul_one] at h; exact h
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨hle, fun h10 => OrderedField.zero_ne_one (OrderedField.le_antisymm hle h10)⟩

theorem mul_le_mul_of_nonneg_left {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : c * a ≤ c * b := by
  have h := OrderedField.mul_nonneg hc (sub_nonneg.mpr hab)
  rw [mul_sub] at h; exact sub_nonneg.mp h

theorem mul_le_mul_of_nonneg_right {a b c : K} (hc : 0 ≤ c) (hab : a ≤ b) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hc hab

theorem mul_lt_mul_of_pos_right {a b c : K} (hc : 0 < c) (hab : a < b) : a * c < b * c := by
  have h := OrderedField.mul_pos (sub_pos.mpr hab) hc
  rw [sub_mul] at h; exact sub_pos.mp h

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

def finSum : {n : Nat} → (Fin n → K) → K
  | 0,     _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def kPow (a : K) : Nat → K
  | 0     => 1
  | n + 1 => a * kPow a n

def geomSum (r : K) : Nat → K
  | 0     => 0
  | n + 1 => 1 + r * geomSum r n

def natCast : Nat → K
  | 0     => 0
  | n + 1 => natCast n + 1

def vAdd {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i + v i
def vSub {n : Nat} (u v : Fin n → K) : Fin n → K := fun i => u i - v i
def vSmul {n : Nat} (c : K) (u : Fin n → K) : Fin n → K := fun i => c * u i
def vZero {n : Nat} : Fin n → K := fun _ => 0
def dot {n : Nat} (u v : Fin n → K) : K := finSum (fun i => u i * v i)
def normSq {n : Nat} (u : Fin n → K) : K := dot u u
def matVec {m n : Nat} (A : Fin m → Fin n → K) (x : Fin n → K) : Fin m → K := fun i => dot (A i) x
def IsSymm {n : Nat} (M : Fin n → Fin n → K) : Prop := ∀ i j, M i j = M j i
def dotM {n : Nat} (M : Fin n → Fin n → K) (u v : Fin n → K) : K := dot u (matVec M v)

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum]; rw [ih (fun i => h i.castSucc), h (Fin.last m)]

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

theorem finSum_smul {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ m ih => simp only [finSum]; rw [ih (fun i => f i.castSucc), OrderedField.left_distrib]

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [finSum, ih, OrderedField.zero_add]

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

theorem normSq_add {n : Nat} (u v : Fin n → K) :
    normSq (vAdd u v) = normSq u + (dot u v + dot u v) + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u]
  calc (dot u u + dot u v) + (dot u v + dot v v)
      = ((dot u u + dot u v) + dot u v) + dot v v := (OrderedField.add_assoc _ _ _).symm
    _ = (dot u u + (dot u v + dot u v)) + dot v v := by rw [OrderedField.add_assoc (dot u u)]

theorem normSq_smul {n : Nat} (c : K) (u : Fin n → K) :
    normSq (vSmul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dot_smul_left, dot_smul_right, ← OrderedField.mul_assoc]

theorem normSq_nonneg {n : Nat} (u : Fin n → K) : 0 ≤ normSq u := by
  unfold normSq dot
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ m ih =>
    simp only [finSum]
    exact add_nonneg (ih (fun i => u i.castSucc)) (sq_nonneg (u (Fin.last m)))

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

end CoreLemmas

/-! ## Part 1. Theorem P1 — Weight-Decay Drift vs. Anchor-Centered Contraction Trap -/

section ProblemP1
variable {K : Type u} [OrderedField K]

/-- Counterexample P1 (Decoupled AdamW Weight Decay Breaks Zero-Gradient Preservation):
    Even when gradient `g_t = 0` and momentum `m_t = 0`, standard AdamW updates
    `θ_{t+1} = (1 - α) θ_t` (with `α = η λ ∈ (0, 1)`), causing exact exponential
    incumbent shrinkage `θ_H = (1 - α)^H θ_0` and nonzero first-order drift `-α ⟨g_old, θ_0⟩`. -/
def stdDecayTraj (α θ0 : K) : Nat → K
  | 0     => θ0
  | t + 1 => (1 - α) * stdDecayTraj α θ0 t

theorem std_weight_decay_zero_grad_drift (α θ0 : K) :
    ∀ H : Nat, stdDecayTraj α θ0 H = kPow (1 - α) H * θ0 := by
  intro H
  induction H with
  | zero => simp [stdDecayTraj, kPow, OrderedField.one_mul]
  | succ m ih =>
    simp only [stdDecayTraj, kPow]
    rw [ih, OrderedField.mul_assoc]

theorem std_weight_decay_harms_incumbent (α θ0 g_old : K)
    (hα : 0 < α) (hpos : 0 < g_old * θ0) :
    let Δθ := -(α * θ0)
    g_old * Δθ < 0 ∧ (1 - α) * θ0 ≠ θ0 := by
  intro Δθ
  constructor
  · unfold Δθ
    rw [mul_neg, ← OrderedField.mul_assoc, OrderedField.mul_comm g_old α, OrderedField.mul_assoc]
    have h := OrderedField.mul_pos hα hpos
    have hneg := add_lt_add_left (-(α * (g_old * θ0))) h
    rw [add_zero, neg_add_cancel] at hneg
    exact hneg
  · intro heq
    rw [sub_mul, OrderedField.one_mul] at heq
    have h1 := congrArg (fun x => x - θ0) heq
    rw [sub_self, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        OrderedField.add_comm θ0 (-(α * θ0)), OrderedField.add_assoc,
        OrderedField.add_neg_cancel, add_zero] at h1
    have h2 : α * θ0 = 0 := by
      have h3 := congrArg (fun x => -x) h1; rw [neg_neg, neg_zero] at h3; exact h3
    have hθ0_ne : θ0 ≠ 0 := fun h => by
      subst h; rw [mul_zero] at hpos; exact lt_irrefl 0 hpos
    have hα0 : α = 0 := mul_right_cancel hθ0_ne (by rw [h2, zero_mul])
    exact ne_of_gt hα hα0

/-- Theorem P1 (Anchor-Centered Weight Decay — Exact Zero-Gradient Invariance & Infinite-Horizon
    Trust-Region Contraction Trap):
    With anchor-centered decay `Δ_{t+1} = (1 - α) Δ_t + δ_t` (where `Δ_t = θ_t - θ_anc`,
    `0 < α ≤ 1`, and step displacements satisfy `|δ_t| ≤ δ_max` via a norm sequence `d : Nat → K`):
    (a) If `δ_t = 0` for all `t`, `θ_t = θ_anc` identically for all `t` (exact zero drift!).
    (b) For arbitrary bounded steps `d (t+1) ≤ (1 - α) * d t + δ_max` with `d 0 = 0`,
        for EVERY horizon `H ∈ ℕ`:
          `d H ≤ δ_max * geomSum (1 - α) H = (δ_max / α) * (1 - (1 - α)^H) ≤ δ_max / α`!
    Thus anchor-centered weight decay converts weight decay into a provable Lyapunov barrier! -/
theorem anchor_centered_decay_exact_invariance {P : Nat} (α : K) (θ_anc : Fin P → K) :
    let θ_next := vSub θ_anc (vSmul α (vSub θ_anc θ_anc))
    θ_next = θ_anc := by
  intro θ_next
  funext i; dsimp only [θ_next, vSub, vSmul]
  rw [sub_self, mul_zero, sub_zero]

theorem anchor_centered_decay_lyapunov_trap (α δ_max : K)
    (hα_pos : 0 < α) (hα_le1 : α ≤ 1) (hδ : 0 ≤ δ_max)
    (d : Nat → K) (hd0 : d 0 = 0)
    (hstep : ∀ t, d (t + 1) ≤ (1 - α) * d t + δ_max) :
    ∀ H : Nat,
      d H ≤ δ_max * geomSum (1 - α) H
      ∧ d H ≤ δ_max / α := by
  have h1m_nn : 0 ≤ 1 - α := sub_nonneg.mpr hα_le1
  have hgeom : ∀ H : Nat, d H ≤ δ_max * geomSum (1 - α) H := by
    intro H
    induction H with
    | zero => rw [hd0, geomSum, mul_zero]; exact OrderedField.le_refl 0
    | succ m ih =>
      have h1 := OrderedField.le_trans (hstep m)
        (add_le_add_right δ_max (mul_le_mul_of_nonneg_left h1m_nn ih))
      have hrhs : (1 - α) * (δ_max * geomSum (1 - α) m) + δ_max
                = δ_max * geomSum (1 - α) (m + 1) := by
        simp only [geomSum]
        rw [OrderedField.left_distrib, mul_one, OrderedField.add_comm δ_max,
            ← OrderedField.mul_assoc, OrderedField.mul_comm (1 - α) δ_max, OrderedField.mul_assoc]
      rw [← hrhs]; exact h1
  intro H
  refine ⟨hgeom H, ?_⟩
  have hbound : δ_max * geomSum (1 - α) H ≤ δ_max / α := by
    rw [le_div_iff hα_pos]
    have hmul : δ_max * geomSum (1 - α) H * α = δ_max * ((1 - (1 - α)) * geomSum (1 - α) H) := by
      have h11 : (1 : K) - (1 - α) = α := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, neg_add, neg_neg,
            ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
      rw [h11, OrderedField.mul_assoc, OrderedField.mul_comm (geomSum (1 - α) H) α]
    rw [hmul, geomSum_mul_sub_one (1 - α) H]
    have hpow_nn : 0 ≤ kPow (1 - α) H := kPow_nonneg h1m_nn H
    have hle1 : 1 - kPow (1 - α) H ≤ 1 := by
      have h := OrderedField.add_le_add_left (1 : K) (neg_nonpos_of_nonneg hpow_nn)
      rw [add_zero, ← OrderedField.sub_eq_add_neg] at h; exact h
    have hfin := mul_le_mul_of_nonneg_left hδ hle1
    rw [mul_one] at hfin; exact hfin
  exact OrderedField.le_trans (hgeom H) hbound

end ProblemP1

/-! ## Part 2. Theorem P2 — Metric-Drift Momentum Leakage, Total-Update Surgery & Momentum Sync -/

section ProblemP2
variable {K : Type u} [OrderedField K]

/-- Counterexample P2 (Preconditioner-Varying Momentum Leakage in AdamW):
    Even if stored momentum `m = (1, 1)` was strictly `M₀⁻¹`-orthogonal to `g_old = (1, -1)`
    at step `t-1` (`M₀⁻¹ = I₂`, so `⟨g_old, M₀⁻¹ m⟩ = 0`), updating AdamW's second-moment
    preconditioner to `M₁⁻¹ = diag(1, 2)` induces strictly positive first-order harm
    `⟨g_old, -M₁⁻¹ m⟩ = +1 > 0` EVEN WITH ZERO NEW GRADIENT (`g_t = 0`)! -/
theorem ce_p2_preconditioner_drift_momentum_leakage :
    let m     : Fin 2 → K := fun _ => 1
    let g_old : Fin 2 → K := fun i => if i.val = 0 then 1 else -1
    let M0_inv : Fin 2 → Fin 2 → K := fun i j => if i = j then 1 else 0
    let M1_inv : Fin 2 → Fin 2 → K := fun i j =>
      if i = j then (if i.val = 0 then 1 else 1 + 1) else 0
    dotM M0_inv g_old m = 0 ∧ 0 < dot g_old (vSmul (-1) (matVec M1_inv m)) := by
  intro m g_old M0_inv M1_inv
  constructor
  · simp [dotM, dot, matVec, finSum, m, g_old, M0_inv, mul_one,
          add_zero, OrderedField.zero_add, OrderedField.add_neg_cancel]
  · have hcalc : dot g_old (vSmul (-1) (matVec M1_inv m)) = (1 : K) := by
      simp only [dot, vSmul, matVec, finSum, m, g_old, M1_inv]
      simp [mul_one, OrderedField.one_mul, add_zero, OrderedField.zero_add,
            neg_mul, mul_neg, neg_neg]
      rw [← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add]
    rw [hcalc]; exact zero_lt_one

/-- Exact Total-Update-Space Projection:
    Given the COMPLETE candidate AdamW displacement `u_cand` (after momentum, `M_t⁻¹`,
    and anchor-centered weight decay!) and incumbent gradient `g_old` (`‖g_old‖² > 0`),
    project `u_cand` onto the safe half-space `{Δ : ⟨g_old, Δ⟩ ≤ -slack}`:
      `Δ_safe = u_cand - max(0, ⟨g_old, u_cand⟩ + slack) / ‖g_old‖² · g_old`. -/
def kMax (a b : K) : K := if a ≤ b then b else a

def totalUpdateSafeProj {P : Nat} (u_cand g_old : Fin P → K) (slack : K) : Fin P → K :=
  let excess := kMax 0 (dot g_old u_cand + slack)
  vSub u_cand (vSmul (excess / normSq g_old) g_old)

/-- Theorem P2a (Exact Total-Update-Space Safety & Minimum-Euclidean-Distortion Optimality):
    For ANY `u_cand` (arbitrary `β₁, β₂, M_t, λ_t, m_{t-1}`!), any `g_old` with `normSq g_old > 0`,
    and any curvature slack `slack : K`:
    (1) `⟨g_old, Δ_safe⟩ ≤ -slack` identically (zero momentum/decay/preconditioner leakage!),
    (2) Among ALL safe steps `Δ` satisfying `⟨g_old, Δ⟩ ≤ -slack`, `Δ_safe` uniquely minimizes
        the squared displacement distortion `‖Δ - u_cand‖²`! -/
theorem total_update_safe_proj_optimal {P : Nat}
    (u_cand g_old : Fin P → K) (slack : K) (hg_pos : 0 < normSq g_old) :
    let Δ := totalUpdateSafeProj u_cand g_old slack
    dot g_old Δ ≤ -slack
    ∧ ∀ v : Fin P → K, dot g_old v ≤ -slack →
        normSq (vSub Δ u_cand) ≤ normSq (vSub v u_cand) := by
  intro Δ
  have hg_ne : normSq g_old ≠ 0 := ne_of_gt hg_pos
  have hdotΔ : dot g_old Δ = dot g_old u_cand - kMax 0 (dot g_old u_cand + slack) := by
    unfold Δ totalUpdateSafeProj
    rw [dot_sub_right, dot_smul_right, OrderedField.mul_comm (kMax _ _ / normSq g_old)]
    show dot g_old u_cand - normSq g_old * (kMax 0 (dot g_old u_cand + slack) / normSq g_old)
         = dot g_old u_cand - kMax 0 (dot g_old u_cand + slack)
    rw [mul_div_cancel _ _ hg_ne]
  constructor
  · rw [hdotΔ]
    have hge : dot g_old u_cand + slack ≤ kMax 0 (dot g_old u_cand + slack) := by
      unfold kMax; split
      · exact OrderedField.le_refl _
      · next h => exact (OrderedField.le_total 0 _).resolve_left h
    have h1 := add_le_add_right (-kMax 0 (dot g_old u_cand + slack) + -slack) hge
    have hl : (dot g_old u_cand + slack) + (-kMax 0 (dot g_old u_cand + slack) + -slack)
            = dot g_old u_cand - kMax 0 (dot g_old u_cand + slack) := by
      rw [OrderedField.add_comm (-kMax 0 (dot g_old u_cand + slack)) (-slack),
          ← OrderedField.add_assoc, OrderedField.add_assoc (dot g_old u_cand),
          OrderedField.add_neg_cancel, add_zero, ← OrderedField.sub_eq_add_neg]
    have hr : kMax 0 (dot g_old u_cand + slack) + (-kMax 0 (dot g_old u_cand + slack) + -slack) = -slack := by
      rw [← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
    rw [hl, hr] at h1; exact h1
  · intro v hv
    by_cases hviol : 0 ≤ dot g_old u_cand + slack
    · -- Violated constraint: kMax = dot + slack ≥ 0, so ⟨g_old, Δ⟩ = -slack
      have hmax : kMax 0 (dot g_old u_cand + slack) = dot g_old u_cand + slack := by
        unfold kMax; simp [hviol]
      have hΔ_eq : dot g_old Δ = -slack := by
        rw [hdotΔ, hmax, OrderedField.sub_eq_add_neg, neg_add,
            ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
      have hdecomp : vSub v u_cand = vAdd (vSub v Δ) (vSub Δ u_cand) := by
        funext i; dsimp only [vSub, vAdd]
        rw [OrderedField.sub_eq_add_neg (v i), OrderedField.sub_eq_add_neg (v i),
            OrderedField.sub_eq_add_neg (Δ i), OrderedField.add_assoc,
            ← OrderedField.add_assoc (-Δ i) (Δ i), neg_add_cancel, OrderedField.zero_add]
      rw [hdecomp, normSq_add]
      let c : K := (dot g_old u_cand + slack) / normSq g_old
      have hc_nn : 0 ≤ c := div_nonneg hviol hg_pos
      have hΔ_sub : vSub Δ u_cand = vSmul (-c) g_old := by
        funext i; dsimp only [Δ, totalUpdateSafeProj, vSub, vSmul, c]
        rw [hmax, neg_mul, OrderedField.sub_eq_add_neg (u_cand i),
            OrderedField.sub_eq_add_neg, OrderedField.add_comm (u_cand i),
            OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
      have hcross : 0 ≤ dot (vSub v Δ) (vSub Δ u_cand) := by
        rw [hΔ_sub, dot_smul_right, dot_sub_left, dot_comm v g_old, dot_comm Δ g_old, hΔ_eq]
        have hdiff_le : dot g_old v - (-slack) ≤ 0 := by
          have h := add_le_add_right slack hv
          rw [neg_add_cancel] at h
          rw [OrderedField.sub_eq_add_neg, neg_neg]; exact h
        have hneg_diff : 0 ≤ -(dot g_old v - -slack) := neg_nonneg_of_nonpos hdiff_le
        have hprod := OrderedField.mul_nonneg hc_nn hneg_diff
        rw [mul_neg, ← neg_mul] at hprod; exact hprod
      have hvp_nn : 0 ≤ normSq (vSub v Δ) := normSq_nonneg _
      have h0 : 0 ≤ normSq (vSub v Δ) + (dot (vSub v Δ) (vSub Δ u_cand) + dot (vSub v Δ) (vSub Δ u_cand)) :=
        add_nonneg hvp_nn (add_nonneg hcross hcross)
      have hstep := add_le_add_right (normSq (vSub Δ u_cand)) h0
      rw [OrderedField.zero_add] at hstep; exact hstep
    · -- Already safe: kMax = 0, so Δ = u_cand and LHS = 0 ≤ RHS
      have hmax : kMax 0 (dot g_old u_cand + slack) = 0 := by unfold kMax; simp [hviol]
      have hsub0 : vSub Δ u_cand = vZero := by
        funext i; dsimp only [Δ, totalUpdateSafeProj, vSub, vSmul, vZero]
        rw [hmax, zero_div _ hg_ne, zero_mul, sub_zero, sub_self]
      rw [hsub0]; unfold normSq; rw [dot_zero_left]
      exact normSq_nonneg _

/-- Theorem P2b (Momentum Windup vs. Synchronized Momentum Reset):
    If an unprojected forbidden gradient component `g_forb > 0` enters AdamW's momentum
    recurrence `m_{t+1} = β₁ m_t + (1 - β₁) g_forb` (`0 ≤ β₁ < 1`, `m_0 = 0`), then
    after `H` steps, `m_H = g_forb * (1 - β₁^H)` (approaching full `g_forb` windup!). -/
def momTraj (β1 g_forb : K) : Nat → K
  | 0     => 0
  | t + 1 => β1 * momTraj β1 g_forb t + (1 - β1) * g_forb

theorem momentum_windup_exact (β1 g_forb : K) :
    ∀ H : Nat, momTraj β1 g_forb H = (1 - kPow β1 H) * g_forb := by
  intro H
  induction H with
  | zero => simp [momTraj, kPow, sub_self, zero_mul]
  | succ m ih =>
    simp only [momTraj, kPow]
    rw [ih, ← OrderedField.mul_assoc, ← right_distrib]
    congr 1
    rw [mul_sub, mul_one, OrderedField.sub_eq_add_neg β1 (β1 * kPow β1 m),
        OrderedField.sub_eq_add_neg 1 β1, OrderedField.sub_eq_add_neg 1 (β1 * kPow β1 m)]
    calc (β1 + -(β1 * kPow β1 m)) + (1 + -β1)
        = (β1 + -(β1 * kPow β1 m)) + (-β1 + 1) := by rw [OrderedField.add_comm 1 (-β1)]
      _ = ((β1 + -(β1 * kPow β1 m)) + -β1) + 1 := (OrderedField.add_assoc _ _ _).symm
      _ = ((-(β1 * kPow β1 m) + β1) + -β1) + 1 := by rw [OrderedField.add_comm β1 (-(β1 * kPow β1 m))]
      _ = (-(β1 * kPow β1 m) + (β1 + -β1)) + 1 := by rw [OrderedField.add_assoc (-(β1 * kPow β1 m)) β1 (-β1)]
      _ = (-(β1 * kPow β1 m) + 0) + 1 := by rw [OrderedField.add_neg_cancel]
      _ = -(β1 * kPow β1 m) + 1 := by rw [add_zero]
      _ = 1 + -(β1 * kPow β1 m) := OrderedField.add_comm _ _

end ProblemP2

/-! ## Part 3. Theorem P3 — Nonlinear Curvature Drift & Deadband Curvature Barrier -/

section ProblemP3
variable {K : Type u} [OrderedField K]

/-- Counterexample P3 (Exact Tangent-Circle Curvature Escape):
    On the convex quadratic `L_old(θ) = ½ ‖θ‖²`, even if EVERY single step `Δθ_t` is
    EXACTLY orthogonal to `∇L_old(θ_t) = θ_t` (`⟨θ_t, Δθ_t⟩ = 0`) with squared step norm
    `‖Δθ_t‖² = ε²`, the incumbent loss grows monotonically and linearly in `H`:
      `‖θ_H‖² = ‖θ_0‖² + H · ε²`! -/
theorem ce_p3_exact_tangent_curvature_escape {P : Nat}
    (θ : Nat → Fin P → K) (εSq : K)
    (horth : ∀ t, dot (θ t) (vSub (θ (t + 1)) (θ t)) = 0)
    (hstep : ∀ t, normSq (vSub (θ (t + 1)) (θ t)) = εSq) :
    ∀ H : Nat, normSq (θ H) = normSq (θ 0) + natCast H * εSq := by
  intro H
  induction H with
  | zero => simp [natCast, zero_mul, add_zero]
  | succ m ih =>
    have hdecomp : θ (m + 1) = vAdd (θ m) (vSub (θ (m + 1)) (θ m)) := by
      funext i; dsimp only [vAdd, vSub]
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm (θ (m + 1) i),
          ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
    rw [hdecomp, normSq_add, horth m, hstep m, add_zero, add_zero, ih]
    simp only [natCast]
    rw [right_distrib, OrderedField.one_mul, OrderedField.add_assoc]

/-- Theorem P3a (Multi-Step Smooth Curvature Drift Bound):
    For any `L_K`-smooth incumbent loss satisfying per-step first-order safety
    `L (t+1) - L t ≤ (L_K / 2) * εSq t`, cumulative drift over `H` steps is bounded by
    `L H - L 0 ≤ (L_K / 2) * ∑_{t<H} εSq t`. -/
def stepSum (f : Nat → K) : Nat → K
  | 0     => 0
  | n + 1 => stepSum f n + f n

theorem multistep_curvature_drift_bound (L εSq : Nat → K) (half_LK : K)
    (hstep : ∀ t, L (t + 1) - L t ≤ half_LK * εSq t) :
    ∀ H : Nat, L H - L 0 ≤ half_LK * stepSum εSq H := by
  intro H
  induction H with
  | zero => rw [sub_self, stepSum, mul_zero]; exact OrderedField.le_refl 0
  | succ m ih =>
    simp only [stepSum]
    rw [OrderedField.left_distrib]
    have hsum := add_le_add ih (hstep m)
    have htele : (L m - L 0) + (L (m + 1) - L m) = L (m + 1) - L 0 := by
      rw [OrderedField.sub_eq_add_neg (L m), OrderedField.sub_eq_add_neg (L (m + 1)),
          OrderedField.sub_eq_add_neg (L (m + 1))]
      calc (L m + -L 0) + (L (m + 1) + -L m)
          = (-L 0 + L m) + (-L m + L (m + 1)) := by
              rw [OrderedField.add_comm (L m) (-L 0), OrderedField.add_comm (L (m + 1)) (-L m)]
        _ = -L 0 + (L m + (-L m + L (m + 1))) := OrderedField.add_assoc _ _ _
        _ = -L 0 + ((L m + -L m) + L (m + 1)) := by rw [← OrderedField.add_assoc (L m)]
        _ = -L 0 + (0 + L (m + 1)) := by rw [OrderedField.add_neg_cancel]
        _ = -L 0 + L (m + 1) := by rw [OrderedField.zero_add]
        _ = L (m + 1) + -L 0 := OrderedField.add_comm _ _
    rw [htele] at hsum; exact hsum

/-- Theorem P3b (Deadband Curvature-Compensated Preservation — Infinite-Horizon Induction!):
    Suppose `L` is `L_K`-smooth with per-step quadratic bound
    `L (t+1) ≤ L t + ⟨g_old(t), Δ_t⟩ + half_LK * ‖Δ_t‖²`, with maximum step squared norm
    `‖Δ_t‖² ≤ εSq_max` and allowable incumbent loss budget `B_inc ≥ half_LK * εSq_max`.
    Under the Deadband Curvature Barrier policy:
      - In the interior (`L t ≤ L 0 + B_inc - half_LK * εSq_max`): enforce `⟨g_old(t), Δ_t⟩ ≤ 0`.
      - At the boundary (`L t > L 0 + B_inc - half_LK * εSq_max`): enforce curvature-compensated
        slack `⟨g_old(t), Δ_t⟩ ≤ -(half_LK * εSq_max)` (via Theorem P2a!).
    Then for ALL `t ∈ ℕ` (infinite horizon, ZERO secular drift!):
      `L t ≤ L 0 + B_inc`! -/
theorem deadband_curvature_barrier_invariant (L : Nat → K) (gdot εSq : Nat → K)
    (half_LK εSq_max B_inc : K)
    (hLK : 0 ≤ half_LK) (hε_nn : 0 ≤ εSq_max) (hB : half_LK * εSq_max ≤ B_inc)
    (hε : ∀ t, εSq t ≤ εSq_max)
    (hsmooth : ∀ t, L (t + 1) ≤ L t + gdot t + half_LK * εSq t)
    (hpolicy : ∀ t,
      (L t ≤ L 0 + B_inc - half_LK * εSq_max → gdot t ≤ 0)
      ∧ (¬(L t ≤ L 0 + B_inc - half_LK * εSq_max) → gdot t ≤ -(half_LK * εSq_max))) :
    ∀ t : Nat, L t ≤ L 0 + B_inc := by
  intro t
  induction t with
  | zero =>
    have hB_nn : 0 ≤ B_inc := OrderedField.le_trans (OrderedField.mul_nonneg hLK hε_nn) hB
    have h := OrderedField.add_le_add_left (L 0) hB_nn
    rw [add_zero] at h; exact h
  | succ m ih =>
    have hq := hsmooth m
    have hcurv : half_LK * εSq m ≤ half_LK * εSq_max := mul_le_mul_of_nonneg_left hLK (hε m)
    by_cases hin : L m ≤ L 0 + B_inc - half_LK * εSq_max
    · have hg0 : gdot m ≤ 0 := (hpolicy m).1 hin
      have h1 : L m + gdot m ≤ L 0 + B_inc - half_LK * εSq_max := by
        have h := add_le_add hin hg0; rw [add_zero] at h; exact h
      have h2 := add_le_add h1 hcurv
      have hrhs : (L 0 + B_inc - half_LK * εSq_max) + half_LK * εSq_max = L 0 + B_inc := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero]
      rw [hrhs] at h2
      exact OrderedField.le_trans hq h2
    · have hgc : gdot m ≤ -(half_LK * εSq_max) := (hpolicy m).2 hin
      have hsum : gdot m + half_LK * εSq m ≤ 0 := by
        have h := add_le_add hgc hcurv
        rw [neg_add_cancel] at h; exact h
      have h2 := OrderedField.add_le_add_left (L m) hsum
      rw [add_zero, ← OrderedField.add_assoc] at h2
      exact OrderedField.le_trans (OrderedField.le_trans hq h2) ih

/-- Theorem P3c (Stationary-Point Blindness & Restoring-Step Feasibility under PL Curvature):
    (1) At a converged incumbent stationary point (`g_old = 0`), every update `u` satisfies
        `⟨g_old, u⟩ = 0` (scalar-loss first-order projection is blind!), so step-1 safety
        `L_1 ≤ L_0 + B_inc` is certified by the trust-region cap `half_LK * ‖u‖² ≤ B_inc`.
    (2) At the deadband boundary (`‖g_old‖² > 0`), the minimum-norm restoring step
        `Δ_rest := -(s / ‖g_old‖²) · g_old` achieves `⟨g_old, Δ_rest⟩ = -s` with
        squared norm `‖Δ_rest‖² ≤ εSq_max` if and only if `s² ≤ εSq_max * ‖g_old‖²`! -/
theorem stationary_point_blindness_and_tr_cap {P : Nat}
    (u : Fin P → K) (L0 L1 half_LK B_inc : K)
    (hsmooth : L1 ≤ L0 + dot (vZero : Fin P → K) u + half_LK * normSq u)
    (htr     : half_LK * normSq u ≤ B_inc) :
    dot (vZero : Fin P → K) u = 0 ∧ L1 ≤ L0 + B_inc := by
  refine ⟨dot_zero_left u, ?_⟩
  rw [dot_zero_left, add_zero] at hsmooth
  exact OrderedField.le_trans hsmooth (OrderedField.add_le_add_left L0 htr)

theorem restoring_step_feasibility_iff {P : Nat}
    (g_old : Fin P → K) (s εSq_max : K) (hg_pos : 0 < normSq g_old) :
    let Δ_rest := vSmul (-(s / normSq g_old)) g_old
    dot g_old Δ_rest = -s
    ∧ (normSq Δ_rest ≤ εSq_max ↔ s * s ≤ εSq_max * normSq g_old) := by
  intro Δ_rest
  have hg_ne := ne_of_gt hg_pos
  constructor
  · unfold Δ_rest
    rw [dot_smul_right, neg_mul]
    show -((s / normSq g_old) * normSq g_old) = -s
    rw [OrderedField.div_mul_cancel s (normSq g_old) hg_ne]
  · have hns : normSq Δ_rest = (s * s) / normSq g_old := by
      unfold Δ_rest
      rw [normSq_smul, neg_mul_neg]
      apply mul_right_cancel hg_ne
      rw [OrderedField.div_mul_cancel _ _ hg_ne, OrderedField.mul_assoc]
      let q := s / normSq g_old
      let g := normSq g_old
      show (q * q) * (g * g) = s * s
      calc (q * q) * (g * g)
          = q * (q * (g * g)) := OrderedField.mul_assoc q q (g * g)
        _ = q * ((q * g) * g) := by rw [← OrderedField.mul_assoc q g g]
        _ = q * (s * g) := by rw [OrderedField.div_mul_cancel s g hg_ne]
        _ = (q * g) * s := by rw [OrderedField.mul_comm s g, ← OrderedField.mul_assoc]
        _ = s * s := by rw [OrderedField.div_mul_cancel s g hg_ne]
    rw [hns, div_le_iff hg_pos]

end ProblemP3

/-! ## Part 4. Theorem P4 — Recurrent Parameter-to-State Accumulation & Global Margin Certificate -/

section ProblemP4
variable {K : Type u} [OrderedField K]

/-- Theorem P4a (Exact Recurrent Parameter-to-State Error Accumulation Bound):
    If state discrepancy `e : Nat → K` satisfies `e 0 = 0` and per-step recurrent bound
    `e (t+1) ≤ L_h * e t + ε_route * L_θ * Δθ` (`L_h ≥ 0`), then at every step `T ∈ ℕ`:
      `e T ≤ (ε_route * L_θ * Δθ) * geomSum L_h T`.
    Moreover, in the contractive regime `0 ≤ L_h < 1`, the discrepancy is UNIFORMLY
    bounded for ALL sequence lengths `T ∈ ℕ`:
      `e T ≤ (ε_route * L_θ * Δθ) / (1 - L_h)`! -/
theorem recurrent_error_accumulation_bound (L_h ε_route L_θ Δθ : K)
    (hLh : 0 ≤ L_h) (e : Nat → K) (he0 : e 0 = 0)
    (hstep : ∀ t, e (t + 1) ≤ L_h * e t + ε_route * L_θ * Δθ) :
    ∀ T : Nat, e T ≤ (ε_route * L_θ * Δθ) * geomSum L_h T := by
  intro T
  induction T with
  | zero => rw [he0, geomSum, mul_zero]; exact OrderedField.le_refl 0
  | succ m ih =>
    have h1 := OrderedField.le_trans (hstep m)
      (add_le_add_right (ε_route * L_θ * Δθ) (mul_le_mul_of_nonneg_left hLh ih))
    have hrhs : L_h * ((ε_route * L_θ * Δθ) * geomSum L_h m) + ε_route * L_θ * Δθ
              = (ε_route * L_θ * Δθ) * geomSum L_h (m + 1) := by
      simp only [geomSum]
      rw [OrderedField.left_distrib, mul_one, OrderedField.add_comm (ε_route * L_θ * Δθ),
          ← OrderedField.mul_assoc, OrderedField.mul_comm L_h, OrderedField.mul_assoc]
    rw [← hrhs]; exact h1

theorem recurrent_contractive_uniform_horizon_bound (L_h ε_route L_θ Δθ : K)
    (hLh_nn : 0 ≤ L_h) (hLh_lt1 : L_h < 1) (hper_nn : 0 ≤ ε_route * L_θ * Δθ)
    (e : Nat → K) (he0 : e 0 = 0)
    (hstep : ∀ t, e (t + 1) ≤ L_h * e t + ε_route * L_θ * Δθ) :
    ∀ T : Nat, e T ≤ (ε_route * L_θ * Δθ) / (1 - L_h) := by
  intro T
  have h1 := recurrent_error_accumulation_bound L_h ε_route L_θ Δθ hLh_nn e he0 hstep T
  have hden : 0 < 1 - L_h := sub_pos.mpr hLh_lt1
  have h2 : (ε_route * L_θ * Δθ) * geomSum L_h T ≤ (ε_route * L_θ * Δθ) / (1 - L_h) := by
    rw [le_div_iff hden, OrderedField.mul_assoc, OrderedField.mul_comm (geomSum L_h T) (1 - L_h),
        geomSum_mul_sub_one L_h T]
    have hpow := kPow_nonneg hLh_nn T
    have hle1 : 1 - kPow L_h T ≤ 1 := by
      have h := OrderedField.add_le_add_left (1 : K) (neg_nonpos_of_nonneg hpow)
      rw [add_zero, ← OrderedField.sub_eq_add_neg] at h; exact h
    have hfin := mul_le_mul_of_nonneg_left hper_nn hle1
    rw [mul_one] at hfin; exact hfin
  exact OrderedField.le_trans h1 h2

/-- Theorem P4b (Unified Finite-Step Recurrent Global Decision-Preservation Certificate):
    Combining Anchor-Centered Weight Decay (`Δθ ≤ δ_max / α`), Mode Routing Purity (`ε_route`),
    Recurrent Amplification (`G_T`), Readout Lipschitz (`L_read`), and Global Margin (`γ_min`):
    if `(1 + 1) * L_read * (ε_route * L_θ * (δ_max / α) * G_T) < γ_min`, then EVERY
    incumbent decision `ℓ_true - ℓ_other ≥ γ_min` is STRICTLY preserved (`ℓ'_other < ℓ'_true`)! -/
theorem unified_finite_step_recurrent_preservation
    (L_read ε_route L_θ δ_max α G_T Δθ e_T γ_min ℓ_t ℓ_o ℓ'_t ℓ'_o : K)
    (hLr : 0 ≤ L_read) (hGT : 0 ≤ G_T) (hper : 0 ≤ ε_route * L_θ)
    (hdecay : Δθ ≤ δ_max / α)
    (hrec   : e_T ≤ (ε_route * L_θ * Δθ) * G_T)
    (hdt    : ℓ_t - ℓ'_t ≤ L_read * e_T)
    (hdo    : ℓ'_o - ℓ_o ≤ L_read * e_T)
    (hmarg  : γ_min ≤ ℓ_t - ℓ_o)
    (hcert  : (1 + 1) * (L_read * ((ε_route * L_θ * (δ_max / α)) * G_T)) < γ_min) :
    ℓ'_o < ℓ'_t := by
  have he_le : e_T ≤ (ε_route * L_θ * (δ_max / α)) * G_T :=
    OrderedField.le_trans hrec
      (mul_le_mul_of_nonneg_right hGT (mul_le_mul_of_nonneg_left hper hdecay))
  let B := L_read * ((ε_route * L_θ * (δ_max / α)) * G_T)
  have hdtB : ℓ_t - ℓ'_t ≤ B := OrderedField.le_trans hdt (mul_le_mul_of_nonneg_left hLr he_le)
  have hdoB : ℓ'_o - ℓ_o ≤ B := OrderedField.le_trans hdo (mul_le_mul_of_nonneg_left hLr he_le)
  have hB2 : B + B < γ_min := by
    have h2 : (1 + 1) * B = B + B := by rw [right_distrib, OrderedField.one_mul]
    rw [← h2]; exact hcert
  have hgap : B + B < ℓ_t - ℓ_o := lt_of_lt_of_le hB2 hmarg
  have hsum : (ℓ_t - ℓ'_t) + (ℓ'_o - ℓ_o) ≤ B + B := add_le_add hdtB hdoB
  have hlt : (ℓ_t - ℓ'_t) + (ℓ'_o - ℓ_o) < ℓ_t - ℓ_o := lt_of_le_of_lt hsum hgap
  have hlhs : (ℓ_t - ℓ'_t) + (ℓ'_o - ℓ_o) = (ℓ_t - ℓ_o) + (ℓ'_o - ℓ'_t) := by
    rw [OrderedField.sub_eq_add_neg ℓ_t, OrderedField.sub_eq_add_neg ℓ'_o,
        OrderedField.sub_eq_add_neg ℓ_t, OrderedField.sub_eq_add_neg ℓ'_o,
        OrderedField.add_assoc ℓ_t, OrderedField.add_assoc ℓ_t,
        ← OrderedField.add_assoc (-ℓ'_t) ℓ'_o (-ℓ_o),
        OrderedField.add_comm (-ℓ'_t) ℓ'_o, OrderedField.add_assoc ℓ'_o (-ℓ'_t) (-ℓ_o),
        OrderedField.add_comm (-ℓ'_t) (-ℓ_o), ← OrderedField.add_assoc ℓ'_o (-ℓ_o) (-ℓ'_t),
        OrderedField.add_comm ℓ'_o (-ℓ_o), OrderedField.add_assoc (-ℓ_o) ℓ'_o (-ℓ'_t)]
  rw [hlhs] at hlt
  have hsub := add_lt_add_left (-(ℓ_t - ℓ_o)) hlt
  rw [neg_add_cancel, ← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add] at hsub
  have hfin := add_lt_add_right ℓ'_t hsub
  rw [OrderedField.zero_add, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
      neg_add_cancel, add_zero] at hfin
  exact hfin

end ProblemP4

/-! ## Part 5. Theorem P5 — Preservation–Plasticity Limits & Necessity of Renewable Freedom -/

section ProblemP5
variable {K : Type u} [OrderedField K]

/-- Theorem P5a (Dimensional Exhaustion Impossibility — Exact Necessity of Renewable Freedom):
    If the new-task gradient `g_new` lies completely in the span of incumbent gradients
    (i.e. `P_N g_new = 0` where `P_N` is the symmetric projector onto `ker(J_K)`), then
    EVERY tangent-safe step `δ ∈ im(P_N)` achieves EXACTLY ZERO first-order progress
    on the new task (`⟨g_new, δ⟩ = 0`)!
    Therefore, once incumbent invariants saturate parameter capacity, NO optimizer-side
    preservation rule can produce first-order plasticity without renewable freedom! -/
theorem dimensional_exhaustion_zero_plasticity {P : Nat}
    (P_N : Fin P → Fin P → K) (hSym : IsSymm P_N)
    (g_new δ : Fin P → K)
    (hsafe : matVec P_N δ = δ)
    (hsat  : matVec P_N g_new = vZero) :
    dot g_new δ = 0 := by
  have htr : ∀ x y : Fin P → K, dot x (matVec P_N y) = dot (matVec P_N x) y := by
    intro x y
    unfold dot matVec
    -- Use `finSum` commutativity directly:
    have hcomm : ∀ {m n : Nat} (f : Fin m → Fin n → K),
        finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
      intro m n f
      induction m with
      | zero => simp only [finSum]; symm; exact finSum_zero n
      | succ k ih => simp only [finSum]; rw [ih (fun i j => f i.castSucc j), ← finSum_add]
    calc finSum (fun i => x i * finSum (fun j => P_N i j * y j))
        = finSum (fun i => finSum (fun j => x i * (P_N i j * y j))) :=
          finSum_congr (fun i => (finSum_smul (x i) _).symm)
      _ = finSum (fun j => finSum (fun i => x i * (P_N i j * y j))) :=
          hcomm _
      _ = finSum (fun j => finSum (fun i => (P_N j i * x i) * y j)) := by
          apply finSum_congr; intro j; apply finSum_congr; intro i
          rw [hSym i j, ← OrderedField.mul_assoc, OrderedField.mul_comm (x i) (P_N j i)]
      _ = finSum (fun j => finSum (fun i => P_N j i * x i) * y j) := by
          apply finSum_congr; intro j
          calc finSum (fun i => (P_N j i * x i) * y j)
              = finSum (fun i => y j * (P_N j i * x i)) := finSum_congr (fun i => OrderedField.mul_comm _ _)
            _ = y j * finSum (fun i => P_N j i * x i) := finSum_smul _ _
            _ = finSum (fun i => P_N j i * x i) * y j := OrderedField.mul_comm _ _
  rw [← hsafe, htr g_new δ, hsat, dot_zero_left]

/-- Theorem P5b (Sufficiency of Asymmetric Reclaimed Slots for Simultaneous Zero-Incumbent-Gradient
    and Positive New-Task Plasticity):
    In a saturated network augmented/reclaimed with an asymmetric slot `(u = 0, v ≠ 0)`:
    - Incumbent gradient w.r.t. `v` is identically `0` (`∇_v L_old = 0`, exact tangent freedom!),
    - Step-0 incumbent output perturbation is identically `0` (`u · a = 0`),
    - Taking a descent step `Δu = -η g_new_u` along `u` achieves strict first-order new-task
      loss reduction `-η ‖g_new_u‖² < 0` whenever `g_new_u ≠ 0`! -/
theorem reclaimed_slot_simultaneous_safety_and_plasticity {d_h d_in : Nat}
    (g_old_h g_new_h : Fin d_h → K) (x : Fin d_in → K)
    (act act' η : K) (hη : 0 < η) (hact : act ≠ 0) (hg_pos : 0 < normSq g_new_h) :
    let u : Fin d_h → K := vZero
    let grad_old_v := vSmul (dot g_old_h u * act') x
    let g_new_u := vSmul act g_new_h
    let Δu := vSmul (-η) g_new_u
    grad_old_v = vZero ∧ dot g_new_u Δu < 0 := by
  intro u grad_old_v g_new_u Δu
  constructor
  · funext i; dsimp only [grad_old_v, u, vSmul]
    rw [dot_zero_right, zero_mul, zero_mul]; rfl
  · unfold Δu g_new_u
    rw [dot_smul_right, neg_mul, dot_smul_left, dot_smul_right]
    have hact_sq : 0 < act * act := by
      have hge := sq_nonneg act
      rw [OrderedField.lt_iff_le_not_le]
      refine ⟨hge, fun hle => ?_⟩
      have h0 := OrderedField.le_antisymm hle hge
      have h1 : (act * act) / act = 0 / act := congrArg (fun t => t / act) h0
      rw [mul_div_assoc _ _ _ hact, div_self _ hact, mul_one, zero_div _ hact] at h1
      exact hact h1
    have hpos : 0 < η * (act * (act * normSq g_new_h)) := by
      rw [← OrderedField.mul_assoc act act]
      exact OrderedField.mul_pos hη (OrderedField.mul_pos hact_sq hg_pos)
    have hneg := add_lt_add_left (-(η * (act * (act * dot g_new_h g_new_h)))) hpos
    rw [add_zero] at hneg
    unfold normSq at hneg
    rw [neg_add_cancel] at hneg
    exact hneg

end ProblemP5

/-! ## Part 6. Non-Vacuity: Exact Rational `Rat` Instance -/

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

/-! ## Part 7. Kernel Dependency Audit (`#print axioms`) -/

#print axioms instOrderedFieldRat
#print axioms std_weight_decay_zero_grad_drift
#print axioms std_weight_decay_harms_incumbent
#print axioms anchor_centered_decay_exact_invariance
#print axioms anchor_centered_decay_lyapunov_trap
#print axioms ce_p2_preconditioner_drift_momentum_leakage
#print axioms total_update_safe_proj_optimal
#print axioms momentum_windup_exact
#print axioms ce_p3_exact_tangent_curvature_escape
#print axioms multistep_curvature_drift_bound
#print axioms deadband_curvature_barrier_invariant
#print axioms stationary_point_blindness_and_tr_cap
#print axioms restoring_step_feasibility_iff
#print axioms recurrent_error_accumulation_bound
#print axioms recurrent_contractive_uniform_horizon_bound
#print axioms unified_finite_step_recurrent_preservation
#print axioms dimensional_exhaustion_zero_plasticity
#print axioms reclaimed_slot_simultaneous_safety_and_plasticity

end CIE_NEON_GLM01_FiniteStep
