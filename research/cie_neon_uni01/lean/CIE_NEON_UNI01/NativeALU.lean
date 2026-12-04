/-
CIE-NEON-UNI01 — Formal Correctness of the Compiled NativeNeuralALU
===================================================================
Proves exact mathematical correctness of all 10 compiled ReLU/affine/bilinear
neural operations in `src/model.py :: NativeNeuralALU` over `Int`, plus a
necessary-condition counterexample for bounded conditional SELECT.
Zero `sorry`, zero custom axioms (Lean 4 core only).
-/

namespace CIE_NEON_UNI01.NativeALU

/-- Exact ReLU over integers, corresponding to `(z > 0) * z` in `NativeNeuralALU._relu_fwd`. -/
def iRelu (z : Int) : Int :=
  if z > 0 then z else 0

/-- 0: ADD = ReLU(a + b) - ReLU(-(a + b)) -/
def aluAdd (a b : Int) : Int :=
  iRelu (a + b) - iRelu (-(a + b))

/-- 1: SUB = ReLU(a - b) - ReLU(-(a - b)) -/
def aluSub (a b : Int) : Int :=
  iRelu (a - b) - iRelu (-(a - b))

/-- 2: SCALE2_ADD = ReLU(2a + b) - ReLU(-(2a + b)) -/
def aluScale2Add (a b : Int) : Int :=
  iRelu (2 * a + b) - iRelu (-(2 * a + b))

/-- 3: MUL = a * b (exact 2nd-order neural bilinear gate) -/
def aluMul (a b : Int) : Int :=
  a * b

/-- 4: CMP_GT = ReLU(a - b) - ReLU(a - b - 1) -/
def aluCmpGt (a b : Int) : Int :=
  iRelu (a - b) - iRelu (a - b - 1)

/-- 5: CMP_EQ = ReLU(a - b + 1) - 2*ReLU(a - b) + ReLU(a - b - 1) -/
def aluCmpEq (a b : Int) : Int :=
  iRelu (a - b + 1) - 2 * iRelu (a - b) + iRelu (a - b - 1)

/-- 6: BOOL_AND = ReLU(a + b - 1) -/
def aluBoolAnd (a b : Int) : Int :=
  iRelu (a + b - 1)

/-- 7: BOOL_NAND = ReLU(2 - a - b) - ReLU(1 - a - b) (EDI O01 exact NAND) -/
def aluBoolNand (a b : Int) : Int :=
  iRelu (2 - a - b) - iRelu (1 - a - b)

/-- 8: SELECT = ReLU(a + M*s - M) + ReLU(b - M*s) (CPU01 exact mask select) -/
def aluSelect (a b s M : Int) : Int :=
  iRelu (a + M * s - M) + iRelu (b - M * s)

/-- Unit step hat at threshold `16*k`: ReLU(a - 16*k + 1) - ReLU(a - 16*k) -/
def modStep16 (a k : Int) : Int :=
  iRelu (a - 16 * k + 1) - iRelu (a - 16 * k)

/-- 9: MOD16 = a - 16 * sum_{k=1..4}(ReLU(a - 16*k + 1) - ReLU(a - 16*k)) -/
def aluMod16 (a : Int) : Int :=
  a - 16 * (modStep16 a 1 + modStep16 a 2 + modStep16 a 3 + modStep16 a 4)

theorem alu_add_exact (a b : Int) : aluAdd a b = a + b := by
  unfold aluAdd iRelu; omega

theorem alu_sub_exact (a b : Int) : aluSub a b = a - b := by
  unfold aluSub iRelu; omega

theorem alu_scale2_add_exact (a b : Int) : aluScale2Add a b = 2 * a + b := by
  unfold aluScale2Add iRelu; omega

theorem alu_mul_exact (a b : Int) : aluMul a b = a * b := by
  rfl

theorem alu_cmp_gt_exact (a b : Int) :
    aluCmpGt a b = if a > b then 1 else 0 := by
  unfold aluCmpGt iRelu; split <;> omega

theorem alu_cmp_eq_exact (a b : Int) :
    aluCmpEq a b = if a = b then 1 else 0 := by
  unfold aluCmpEq iRelu; split <;> omega

theorem alu_bool_and_exact (a b : Int)
    (ha : a = 0 ∨ a = 1) (hb : b = 0 ∨ b = 1) :
    aluBoolAnd a b = a * b := by
  unfold aluBoolAnd iRelu
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> decide

theorem alu_bool_nand_exact (a b : Int)
    (ha : a = 0 ∨ a = 1) (hb : b = 0 ∨ b = 1) :
    aluBoolNand a b = 1 - a * b := by
  unfold aluBoolNand iRelu
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> decide

theorem alu_select_exact (a b s M : Int)
    (ha0 : 0 ≤ a) (haM : a ≤ M) (hb0 : 0 ≤ b) (hbM : b ≤ M)
    (hs : s = 0 ∨ s = 1) :
    aluSelect a b s M = if s = 1 then a else b := by
  unfold aluSelect iRelu
  rcases hs with rfl | rfl
  · simp; omega
  · simp; omega

theorem alu_mod16_exact (a : Int) (h0 : 0 ≤ a) (h64 : a < 64) :
    aluMod16 a = a % 16 := by
  unfold aluMod16 modStep16 iRelu
  omega

/-- Counterexample showing boundedness `a ≤ M` is strictly necessary for exact SELECT:
    for `M = 64, a = 65, b = 0, s = 0`, `aluSelect` leaks `+1 ≠ 0`. -/
theorem alu_select_overflow_counterexample :
    aluSelect 65 0 0 64 = 1 ∧ (1 : Int) ≠ 0 := by
  decide

end CIE_NEON_UNI01.NativeALU
