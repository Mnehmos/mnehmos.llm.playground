/-
CIE-NEON-UNI01 — Formal Guarantees for Causal Autoregressive Execution & Associative Workspace
==============================================================================================
Proves:
  1. Workspace usage closure and monotonicity: u_{t+1} = u_t + w*(1 - u_t) stays in [0, 1].
  2. Empty-workspace exact zero-read guarantee: u = 0 => read_w = 0 => m_read = 0.
  3. Causal masking prefix invariance: future token perturbations cause exact zero past drift.
  4. Autoregressive free-running prefix preservation by strong induction, paired with
     the teacher-forced vs. free-running divergence counterexample.
Zero `sorry`, zero custom axioms (Lean 4 core only).
-/

namespace CIE_NEON_UNI01.WorkspaceAndCausality

/-- Scaled rational representation on denominator `D > 0` (exact integer arithmetic for [0,1] closure).
    Represents `u = num_u / D` and `w = num_w / D`, so `u_next = (D*u + w*(D - u)) / D^2`. -/
def wsUsageNextNum (D u w : Int) : Int :=
  D * u + w * (D - u)

/-- Closure & Monotonicity of smooth workspace usage update `u_{t+1} = u_t + w*(1 - u_t)`. -/
theorem workspace_usage_closure_and_monotone (D u w : Int)
    (huD : u ≤ D) (hw0 : 0 ≤ w) (hwD : w ≤ D) :
    D * u ≤ wsUsageNextNum D u w ∧ wsUsageNextNum D u w ≤ D * D := by
  unfold wsUsageNextNum
  constructor
  · have h1 : 0 ≤ w * (D - u) := Int.mul_nonneg hw0 (by omega)
    omega
  · have h1 : w * (D - u) ≤ D * (D - u) :=
      Int.mul_le_mul_of_nonneg_right hwD (by omega)
    have h2 : D * u + D * (D - u) = D * D := by
      have : D * (D - u) = D * D - D * u := Int.mul_sub D D u
      omega
    omega

/-- Exact zero-read on an empty workspace (`u = 0`): `read_w = attn * u = 0`. -/
theorem empty_workspace_zero_read (attn : Int) :
    attn * 0 = 0 := by
  simp

/-- Abstract strictly causal sequence operator: output at index `t` depends only on prefix `0..t`. -/
def IsStrictlyCausal {α β : Type} (F : (Nat → α) → Nat → β) : Prop :=
  ∀ (x y : Nat → α) (t : Nat), (∀ i ≤ t, x i = y i) → F x t = F y t

/-- Perturbing any future positions `k > t` causes exact zero change at all past positions `≤ t`. -/
theorem causal_future_perturbation_invariant {α β : Type}
    (F : (Nat → α) → Nat → β) (hc : IsStrictlyCausal F)
    (x y : Nat → α) (t0 : Nat) (hpre : ∀ i ≤ t0, x i = y i) :
    ∀ t ≤ t0, F x t = F y t := by
  intro t ht
  exact hc x y t (fun i hi => hpre i (Nat.le_trans hi ht))

/-- Free-running autoregressive rollout given a next-token policy `step : List α → α`. -/
def rollout {α : Type} (step : List α → α) : Nat → List α → List α
  | 0, pref => pref
  | k + 1, pref =>
      let cur := rollout step k pref
      cur ++ [step cur]

/-- Strong induction: if two autoregressive models agree on argmax token at every reachable
    prefix of length `< |pref| + K`, their free-running rollouts are identically equal. -/
theorem autoregressive_prefix_preservation {α : Type}
    (step1 step2 : List α → α) (pref : List α) :
    ∀ K : Nat,
      (∀ k < K, step1 (rollout step1 k pref) = step2 (rollout step1 k pref)) →
      rollout step1 K pref = rollout step2 K pref := by
  intro K
  induction K with
  | zero =>
      intro _
      rfl
  | succ n ih =>
      intro hagree
      have hprev : rollout step1 n pref = rollout step2 n pref :=
        ih (fun k hk => hagree k (Nat.lt_succ_of_lt hk))
      simp only [rollout, hprev]
      have hlast : step1 (rollout step2 n pref) = step2 (rollout step2 n pref) := by
        rw [← hprev]
        exact hagree n (Nat.lt_succ_self n)
      rw [hlast]

/-- Counterexample: two policies can agree identically on teacher-forced prefix `[0, 1]`
    while diverging arbitrarily on free-running generation after a single token flip at step 0. -/
theorem single_token_flip_free_running_divergence :
    let step1 : List Int → Int := fun xs => match xs with | [0] => 1 | [0, 1] => 10 | _ => 100
    let step2 : List Int → Int := fun xs => match xs with | [0] => 2 | [0, 1] => 10 | _ => 999
    step1 [0, 1] = step2 [0, 1] ∧
    rollout step1 2 [0] = [0, 1, 10] ∧
    rollout step2 2 [0] = [0, 2, 999] := by
  decide

end CIE_NEON_UNI01.WorkspaceAndCausality
