/-
  EDI-M01 obligation 1 — the NAND threshold cell, functional completeness and
  finite state-transition realizability.

  Python correspondence (audited): EDI01 `NeuralComputer.nand` computes
  `(2 - a - b > 0)` on int8 arrays; EDI02/03/04 `Gates.N` computes the same
  expression on uint8.  Inputs are always 0/1 (leaves, constants or previous
  NAND outputs), so the binary-domain hypothesis of `neuron_realizes_nand`
  holds on every reachable call.
-/
import EDI.Basic

namespace EDI

/-- A two-input threshold neuron with integer weights, integer bias and a
strict positive threshold. -/
def neuron (w₁ w₂ bias : Int) (x₁ x₂ : Int) : Bool := decide (w₁ * x₁ + w₂ * x₂ + bias > 0)

/-- Same neuron with a non-strict threshold (`≥ 0`). -/
def neuronGe (w₁ w₂ bias : Int) (x₁ x₂ : Int) : Bool := decide (w₁ * x₁ + w₂ * x₂ + bias ≥ 0)

/-- Encoding of a Boolean as a 0/1 activation. -/
def b2i (b : Bool) : Int := if b then 1 else 0

/-- **O1.a** The shared cell (weights −1, −1, bias 2, strict positive threshold)
realizes Boolean NAND on binary inputs. -/
theorem neuron_realizes_nand (x y : Bool) :
    neuron (-1) (-1) 2 (b2i x) (b2i y) = bnand x y := by
  cases x <;> cases y <;> decide

/-- **O1.a′ (counterexample)** Strictness is essential: with a non-strict
threshold the same weights compute a constant-true cell, not NAND. -/
theorem nonstrict_threshold_is_not_nand :
    neuronGe (-1) (-1) 2 (b2i true) (b2i true) ≠ bnand true true := by decide

/-- The cell's output is again a 0/1 activation, so cells compose without
leaving the binary domain (closure of the binary domain). -/
theorem neuron_output_binary (x y : Bool) :
    b2i (neuron (-1) (-1) 2 (b2i x) (b2i y)) = 0 ∨
    b2i (neuron (-1) (-1) 2 (b2i x) (b2i y)) = 1 := by
  cases x <;> cases y <;> decide

open Expr

/-- Shannon expansion step used by completeness. -/
def shannon (k : Nat) (e₀ e₁ : Expr) : Expr :=
  or (and (var k) e₁) (and (not (var k)) e₀)

theorem eval_shannon (k : Nat) (e₀ e₁ : Expr) (ρ : Nat → Bool) :
    (shannon k e₀ e₁).eval ρ = if ρ k then e₁.eval ρ else e₀.eval ρ := by
  unfold shannon; cases h : ρ k <;> simp [h]

/-- **O1.b Functional completeness.**  Every Boolean function of the first `n`
variables is computed by some NAND expression over those variables and the
constants. -/
theorem functional_completeness :
    ∀ (n : Nat) (f : (Nat → Bool) → Bool), DependsOnlyOn n f →
      ∃ e : Expr, e.VarsLt n ∧ ∀ ρ, e.eval ρ = f ρ := by
  intro n
  induction n with
  | zero =>
    intro f hf
    refine ⟨const (f (fun _ => false)), trivial, fun ρ => ?_⟩
    simp only [eval_const]
    exact hf _ _ (fun i hi => absurd hi (Nat.not_lt_zero i))
  | succ n ih =>
    intro f hf
    have hdep : ∀ v : Bool, DependsOnlyOn n (fun ρ => f (upd ρ n v)) := by
      intro v ρ σ h
      apply hf
      intro i hi
      unfold upd
      by_cases hin : i = n
      · simp [hin]
      · simp only [hin, if_false]; exact h i (by omega)
    obtain ⟨e₀, hv₀, he₀⟩ := ih _ (hdep false)
    obtain ⟨e₁, hv₁, he₁⟩ := ih _ (hdep true)
    refine ⟨shannon n e₀ e₁, ?_, fun ρ => ?_⟩
    · have hn : (var n).VarsLt (n+1) := Nat.lt_succ_self n
      have h0 := VarsLt.mono (Nat.le_succ n) hv₀
      have h1 := VarsLt.mono (Nat.le_succ n) hv₁
      exact ⟨⟨⟨⟨hn, h1⟩, ⟨hn, h1⟩⟩, ⟨⟨hn, h1⟩, ⟨hn, h1⟩⟩⟩,
             ⟨⟨⟨⟨hn, hn⟩, h0⟩, ⟨⟨hn, hn⟩, h0⟩⟩, ⟨⟨⟨hn, hn⟩, h0⟩, ⟨⟨hn, hn⟩, h0⟩⟩⟩⟩
    · rw [eval_shannon]
      have key : ∀ v : Bool, ρ n = v → f (upd ρ n v) = f ρ := by
        intro v hv
        apply hf
        intro i _
        unfold upd
        by_cases hin : i = n
        · subst hin; simp [hv]
        · simp [hin]
      cases h : ρ n
      · simp only [Bool.false_eq_true, if_false]; rw [he₀]; exact key false h
      · simp only [if_true]; rw [he₁]; exact key true h

/-! ### Finite state-transition realizability

A synchronous machine has `k` state bits and an unbounded supply of input bits.
Its next-state function reads the current state bits at positions `< k` and the
input bits shifted above `k`. -/

/-- Join a state vector and an input vector into one assignment:
positions `< k` are state bits, positions `k + j` are input bit `j`. -/
def join (k : Nat) (s x : Nat → Bool) : Nat → Bool :=
  fun i => if i < k then s i else x (i - k)

/-- Abstract machine run: `δ ρ j` is the next value of state bit `j`. -/
def runSpec (k : Nat) (δ : (Nat → Bool) → Nat → Bool) (s₀ : Nat → Bool)
    (input : Nat → Nat → Bool) : Nat → Nat → Bool
  | 0 => s₀
  | t+1 => fun j => if j < k then δ (join k (runSpec k δ s₀ input t) (input t)) j else false

/-- Run of a bank of NAND circuits `C j` clocked synchronously. -/
def runCircuit (k : Nat) (C : Nat → Expr) (s₀ : Nat → Bool)
    (input : Nat → Nat → Bool) : Nat → Nat → Bool
  | 0 => s₀
  | t+1 => fun j => if j < k then (C j).eval (join k (runCircuit k C s₀ input t) (input t)) else false

/-- **O1.c Finite state-transition realizability.**  If every next-state bit
depends only on the state bits and the first `m` input bits, then a bank of NAND
circuits realizes the transition, and the recurrent circuit's trace equals the
abstract machine's trace at every time step, for every input stream. -/
theorem transition_realizable (k m : Nat) (δ : (Nat → Bool) → Nat → Bool)
    (hδ : ∀ j, j < k → DependsOnlyOn (k + m) (fun ρ => δ ρ j)) :
    ∃ C : Nat → Expr, (∀ j, j < k → (C j).VarsLt (k + m)) ∧
      ∀ s₀ input t, runCircuit k C s₀ input t = runSpec k δ s₀ input t := by
  classical
  have ex : ∀ j, ∃ e : Expr, j < k → (e.VarsLt (k + m) ∧ ∀ ρ, e.eval ρ = δ ρ j) := by
    intro j
    by_cases hj : j < k
    · obtain ⟨e, he, hev⟩ := functional_completeness (k + m) _ (hδ j hj)
      exact ⟨e, fun _ => ⟨he, hev⟩⟩
    · exact ⟨const false, fun h => absurd h hj⟩
  let C : Nat → Expr := fun j => Classical.choose (ex j)
  have hC : ∀ j, j < k → ((C j).VarsLt (k + m) ∧ ∀ ρ, (C j).eval ρ = δ ρ j) :=
    fun j => Classical.choose_spec (ex j)
  refine ⟨C, fun j hj => (hC j hj).1, ?_⟩
  intro s₀ input t
  induction t with
  | zero => rfl
  | succ t ih =>
    funext j
    simp only [runCircuit, runSpec, ih]
    split
    · next hj => exact (hC j hj).2 _
    · rfl

end EDI
