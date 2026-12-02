# CIE-NEON-08 — Codex Formal Verification Handoff Specification (Section 13)

**Status:** `PROPOSED_FOR_CODEX_NOT_LEAN_VERIFIED` — **None** of the `NEON08-*` theorems below have been formally verified by the Lean 4 kernel. Codex owns independent Lean 4 formalization, statement auditing, counterexample formalization, and kernel checking.  
**Target Lean Foundation:** Compatible with `CIE_FV02.Foundations` (`OrderedField K`, `Rat`, `Fin n`, `finSum`, `dot`, `normSq`, `matVec`, `matMul`, `matTrans`, `IsOrthogonal`, `kAbs`, `kMin`, `kMax`) in [Foundations.lean](file:///c:/dev/llm%20playground/research/cie_neon_glm01/lean/cie_fv02/CIE_FV02/Foundations.lean).  
**Machine-Readable Mirror:** [CODEX_THEOREM_SPECS.json](file:///c:/dev/llm%20playground/research/cie_neon_08/CODEX_THEOREM_SPECS.json)  
**Exact-Rational Witness Suite:** [verify_neon08.py](file:///c:/dev/llm%20playground/research/cie_neon_08/verify_neon08.py) (16/16 rational witnesses & counterexamples checked).

---

## Shared Dependency Definitions Proposed for `CIE_NEON08.Foundations`

All Lean signatures below assume `import CIE_FV02.Foundations`, `open CIE_FV02`, and `{K : Type u} [OrderedField K]`.

```lean
/-- Finite expectation over `Fin h` with nonnegative weights summing to 1. -/
def finExpect {K : Type u} [OrderedField K] {h : Nat}
    (mu : Fin h → K) (f : Fin h → K) : K :=
  finSum (fun i => mu i * f i)

/-- Minimum of a nonempty finite family `f : Fin (a + 1) → K`. -/
def finMin {K : Type u} [OrderedField K] : {n : Nat} → (Fin (n + 1) → K) → K
  | 0,     f => f ⟨0, Nat.zero_lt_succ 0⟩
  | n + 1, f => kMin (finMin (fun i : Fin (n + 1) => f i.castSucc)) (f (Fin.last (n + 1)))

/-- Valid discrete probability distribution over `Fin h`. -/
structure IsProbDist {K : Type u} [OrderedField K] {h : Nat} (mu : Fin h → K) : Prop where
  nonneg : ∀ i, 0 ≤ mu i
  sum_one : finSum mu = 1
```

---

## Principal Theorem Specifications (`NEON08-B1` through `NEON08-H1`)

### 1. `NEON08-B1` — Fixed-Repertoire Selection Ceiling & N&S Constructive Escape
- **Statement:** For any finite repertoire `Fin (a + 1)`, hypothesis space `Fin h`, probability distribution `mu`, and cost matrix `J : Fin (a + 1) → Fin h → K`: (1) every selector `pi : Fin h → Fin (a + 1)` with investigative cost `c_inv ≥ 0` satisfies net savings `≤ delta_sel - c_inv`; (2) a constructed strategy `J_new : Fin h → K` with per-episode overhead `c_op` and one-time build cost `F_build` strictly outperforms the omniscient oracle over `N ≥ 1` episodes **iff** `S_const > c_op + F_build / natCast N`.
- **Dependencies:** `OrderedField K`, `finExpect`, `finMin`, `IsProbDist`, `natCast`.
- **Informal Proof:** Pointwise `finMin (fun s => J s i) ≤ J (pi i) i`; multiply by `mu i ≥ 0` and sum for (1). For (2), subtract `F_build + N * (E[J_new] + c_op)` from `N * E[finMin J]` and divide by `natCast N > 0`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_B1_selection_ceiling_and_escape
    {K : Type u} [OrderedField K] {a h : Nat}
    (mu : Fin h → K) (hmu : IsProbDist mu)
    (J : Fin (a + 1) → Fin h → K)
    (pi : Fin h → Fin (a + 1)) (c_inv : K)
    (J_new : Fin h → K) (c_op F_build : K) (N : Nat) (hN : 0 < N) :
    (let J_stat := finMin (fun s => finExpect mu (fun i => J s i))
     let J_ora  := finExpect mu (fun i => finMin (fun s => J s i))
     let S_const := finExpect mu (fun i => finMin (fun s => J s i) - J_new i)
     (J_stat - (finExpect mu (fun i => J (pi i) i) + c_inv) ≤ (J_stat - J_ora) - c_inv) ∧
     (F_build + natCast N * (finExpect mu J_new + c_op) < natCast N * J_ora ↔
      c_op + F_build / natCast N < S_const))
```
- **Required Libraries:** Zero external libraries beyond `CIE_FV02.Foundations` (pure Lean 4 core).
- **Minimal Concrete Example:** `K = Rat`, `h = 2`, `a = 1`, `mu = [1/2, 1/2]`, `J = [[96, 104], [104, 96]]`, `J_new = [70, 70]`, `c_op = 2`, `F_build = 100`, `N = 5` (`net = +20 > 0`).
- **Counterexample to Stronger Claim:** Same witness at `N = 4`: `S_const = 26 > c_op = 2`, yet `net = -4 < 0`.
- **Unresolved Proof Obligations:** Prove helper lemmas `finMin_le` (`∀ i, finMin f ≤ f i`), `le_finMin` (`(∀ i, x ≤ f i) → x ≤ finMin f`), and `natCast_pos_of_pos`.

---

### 2. `NEON08-B2` — Super-Additive Compositional Capability Emergence & Failure-Invariant Impossibility
- **Statement:** (1) Sequential composition `s2 ∘ s1` unlocks a goal state `s0` outside `Reach(s1) ∪ Reach(s2)` iff `s1` maps `s0` into the cost-and-preservation-feasible precondition of `s2`. (2) If every primitive preserves the common failure set `F`, then every finite word `w : List (Fin a)` maps `F` into `F`.
- **Dependencies:** `OrderedField K`, `List`.
- **Informal Proof:** Part (1) by definition of `Reach`; Part (2) by structural induction on `w : List (Fin a)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_B2_failure_invariant_collapse
    {S : Type u} {a : Nat}
    (step : Fin a → S → S) (Fail : S → Prop)
    (hinv : ∀ (k : Fin a) (s : S), Fail s → Fail (step k s)) :
    ∀ (w : List (Fin a)) (s : S), Fail s → Fail (w.foldl (fun st k => step k st) s)
```
- **Required Libraries:** Lean 4 core (`List.foldl`).
- **Minimal Concrete Example:** 3-state witness `Fin 3` (`s0=0, s1=1, s2=2`) with `sigma1(0)=1, sigma2(1)=2, sigma2(0)=0` (`sigma2 ∘ sigma1 (0) = 2`).
- **Counterexample to Stronger Claim:** Reverse order `sigma1 ∘ sigma2 (0) = 1 ≠ 2` (refutes commutativity of emergence).
- **Unresolved Proof Obligations:** Formalize the cost/degradation coupling record (`kappa_12`) for the N&S emergence biconditional alongside the collapse induction theorem.

---

### 3. `NEON08-B3` — Atomic Strategy Factorization & Bundle-Interference Resolution
- **Statement:** Under exact 2-atom Möbius decomposition `L(S), D(S)`, if atom 1 restores safety (`D({1}) ≤ B_safe < D(∅)`) while atom 2 adds drag (`Delta_2 + I_12 > 0`, `delta_2 + iota_12 ≥ 0`) with `Delta_1 + Delta_2 + I_12 > 0`, then: (1) `L(∅) < L({1,2})` (unconstrained `L`-minimizer picks unsafe `∅`), and (2) `{1}` strictly Pareto-dominates `{1,2}` (`L({1}) < L({1,2})` and `D({1}) ≤ D({1,2}) ≤ B_safe`).
- **Dependencies:** `OrderedField K`.
- **Informal Proof:** Direct algebraic expansion of the 4 subset values in terms of Möbius coefficients `L0, Delta1, Delta2, I12, D0, delta1, delta2, iota12`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_B3_bundle_masking_and_factor_dominance
    {K : Type u} [OrderedField K]
    (L0 dL1 dL2 I12 D0 dD1 dD2 i12 B_safe : K)
    (h_unsafe0 : B_safe < D0)
    (h_safe1   : D0 + dD1 ≤ B_safe)
    (h_safe12  : D0 + dD1 + dD2 + i12 ≤ B_safe)
    (h_dragL   : 0 < dL2 + I12)
    (h_dragD   : 0 ≤ dD2 + i12)
    (h_mask    : 0 < dL1 + dL2 + I12) :
    (L0 < L0 + dL1 + dL2 + I12) ∧
    (L0 + dL1 < L0 + dL1 + dL2 + I12) ∧
    (D0 + dD1 ≤ D0 + dD1 + dD2 + i12)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** GLM01-isomorphic `Rat` witness: `L0=20/100, dL1=2/100, dL2=18/100, I12=10/100, D0=85/100, dD1=-81/100, dD2=1/100, i12=0, B_safe=5/100`.
- **Counterexample to Stronger Claim:** 4-atom witness (`verify_neon08.py`) where simultaneous 1-round LOAO drops all 4 atoms (`loss=100`), missing the global optimum `{1,2,3}` (`loss=80`).
- **Unresolved Proof Obligations:** Extend to arbitrary finite `Fin m` Möbius inversion (`Finset` or `Fin (2^m)` bitmask representation) and formalize the sequential LOAO optimality proof under the No-Masked-Synergy hypothesis.

---

### 4. `NEON08-B4` — Second-Order Discovery-Operator Construction & Miss-Rate Impossibility Ceiling
- **Statement:** Under symmetry quotient compression factor `M ≥ 1` (`c_K = C_search / M`, `C_fb = C_search`, matched execution quality `J_K = J_D0`) and `F_K > 0`, `C_search > 0`, if `1 - 1/M ≤ p_miss`, then for EVERY horizon `T : Nat`, total meta-constructor expenditure strictly exceeds base discovery expenditure.
- **Dependencies:** `OrderedField K`, `natCast`.
- **Informal Proof:** Each task's saving is `C_search * (1 - 1/M - p_miss) ≤ 0`; summing `T` nonpositive terms cannot exceed `F_K > 0`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_B4_miss_rate_impossibility
    {K : Type u} [OrderedField K]
    (C_search J_base F_K p_miss M : K) (T : Nat)
    (hC : 0 < C_search) (hF : 0 < F_K) (hM : 0 < M)
    (hp : 1 - 1 / M ≤ p_miss) :
    natCast T * (C_search + J_base) <
    F_K + natCast T * (C_search / M + (1 - p_miss) * J_base + p_miss * (C_search + J_base))
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `C_search=64, J_base=10, F_K=200, M=8`: at `p_miss=0`, `T=4` beats base by `+24`; at `p_miss=7/8`, `T=1000` loses by `-200`.
- **Counterexample to Stronger Claim:** `p_miss = 0` at `T = 3` still loses by `-32` (proving `p_miss < 1 - 1/M` is necessary but not sufficient without large enough `T`).
- **Unresolved Proof Obligations:** Prove the heterogeneous per-task `finSum` version over `Fin T` for non-identical task costs.

---

### 5. `NEON08-A1` — Five-Tier Epistemic-Decision Lattice & Exponential Separation
- **Statement:** (1) On `Fin h`, `~_ID ⊆ ~_cost ⊆ ~_rank ⊆ ~_dec`; (2) For any `m ≥ 1`, explicit `H_m = Fin (2^m)` has `2^m` distinct cost pairs yet only `2` decision classes resolved by 1 binary query.
- **Dependencies:** `OrderedField K`, `Equivalence` (Lean 4 core).
- **Informal Proof:** Transitivity of function congruence (`f x = f y → g (f x) = g (f y)`). Explicit bit-0 construction for separation witness.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_A1_refinement_chain
    {K : Type u} [OrderedField K] {a h : Nat}
    (J : Fin (a + 1) → Fin h → K) (x y : Fin h) :
    (x = y → ∀ s, J s x = J s y) ∧
    ((∀ s, J s x = J s y) → ∀ s t, (J s x ≤ J t x ↔ J s y ≤ J t y)) ∧
    ((∀ s t, (J s x ≤ J t x ↔ J s y ≤ J t y)) →
      ∀ s, (∀ t, J s x ≤ J t x) ↔ (∀ t, J s y ≤ J t y))
```
- **Required Libraries:** `CIE_FV02.Foundations` (plus `Nat.pow` for the `2^m` separation witness and `b^d` decision-tree leaf count lemma).
- **Minimal Concrete Example:** `m = 10` (`|H|=1024`, 1024 cost classes, 2 decision classes, 1 binary query).
- **Counterexample to Stronger Claim:** Parity function on `{0,1}^4`: no `< 4` coordinate queries resolve `~_dec`.
- **Unresolved Proof Obligations:** Formalize inductive `DecisionTree` type and prove `leaves(tree) ≤ b^(depth(tree))` + pigeonhole lower bound `b^d ≥ |H / ~|` (note: may benefit from `Mathlib` `Fintype.card` or self-contained `Fin`-quotient cardinality).

---

### 6. `NEON08-A2` — EVDSI Universal Upper Bound & Global Negative-EVOI Stopping Certificate
- **Statement:** For any finite partition of `Fin h` into observation cells `g : Fin h → Fin o` with probe cost `c_q`, gross information value is at most `Delta_reg(mu) = finMin_a E[J(a,h)] - E[finMin_a J(a,h)]`; hence `Delta_reg(mu) ≤ c_q → EVDSI(q; mu) ≤ 0`.
- **Dependencies:** `OrderedField K`, `finExpect`, `finMin`, `IsProbDist`.
- **Informal Proof:** Pointwise `finMin_s J(s, i) ≤ J(s*, i)` inside each cell `o`; summing weighted cell minima over `o` recovers `E[finMin_s J(s, i)] ≤ sum_o min_s sum_{i : g i = o} mu(i) J(s, i)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_A2_evdsi_stopping_certificate
    {K : Type u} [OrderedField K] {a h o : Nat}
    (mu : Fin h → K) (hmu : IsProbDist mu)
    (J : Fin (a + 1) → Fin h → K)
    (obs : Fin h → Fin o) (c_q : K)
    (hstop : finMin (fun s => finExpect mu (fun i => J s i))
             - finExpect mu (fun i => finMin (fun s => J s i)) ≤ c_q) :
    finMin (fun s => finExpect mu (fun i => J s i))
    - finSum (fun k : Fin o =>
        finMin (fun s => finSum (fun i : Fin h => if obs i = k then mu i * J s i else 0)))
    - c_q ≤ 0
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `H = {0,1}^2`, `Delta_reg = 5`, `c_q = 5` → `EVDSI = 0 ≤ 0`.
- **Counterexample to Stronger Claim:** Exact 2-probe XOR witness (`c1 = c2 = 1`, `EVDSI(q1) = -1 < 0`, `EVDSI(q2) = -1 < 0`, yet `EVDSI((q1, q2)) = +3 > 0`), proving 1-step negative EVDSI does NOT imply multi-step stopping.
- **Unresolved Proof Obligations:** Prove the partition-sum reindexing lemma `finSum (fun k => finSum (fun i => if obs i = k then f i else 0)) = finSum f`, and extend to arbitrary adaptive `DecisionTree` policies.

---

### 7. `NEON08-C1` — Strict Automorphism Hierarchy & Cost-Margin Stability Criterion
- **Statement:** If semantic relabeling `phi` satisfies `|J(a, phi(r)) - J(a, r)| ≤ eta(a)` for all `a` and `eta(a*) + eta(a) < J(a, r) - J(a*, r)` for all `a ≠ a*`, then `J(a*, phi(r)) < J(a, phi(r))` for all `a ≠ a*` (so `phi` preserves the optimal strategy).
- **Dependencies:** `OrderedField K`, `kAbs`, `kAbs_le_iff`.
- **Informal Proof:** Apply `kAbs_le_iff` to `J(a*, phi r) - J(a*, r) ≤ eta(a*)` and `J(a, r) - J(a, phi r) ≤ eta(a)`, then add.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_C1_margin_stability
    {K : Type u} [OrderedField K] {R : Type v} {a : Nat}
    (J : Fin (a + 1) → R → K) (phi : R → R) (r : R)
    (a_star : Fin (a + 1)) (eta : Fin (a + 1) → K)
    (hdist : ∀ s, kAbs (J s (phi r) - J s r) ≤ eta s)
    (hmargin : ∀ s, s ≠ a_star → eta a_star + eta s < J s r - J a_star r) :
    ∀ s, s ≠ a_star → J a_star (phi r) < J s (phi r)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** 30 cyclic relabelings on base `(100, 130)` (`2` in `Aut_op`, `28` cost-changing in `Aut_dec \ Aut_op`, `0` winner flips).
- **Counterexample to Stronger Claim:** Relabeling shifting `(100, 130) → (120, 115)` (`eta0 + eta1 = 35 > 30`) flips winner from `a0` to `a1`.
- **Unresolved Proof Obligations:** Also formalize the subgroup closure proofs (`Aut_op ≤ Aut_dec ≤ Aut_sem`) using `Equiv` or explicit bijection records.

---

### 8. `NEON08-C2` — Representation Transformation Amortization & Lossy Quotient Collision Bound
- **Statement:** (1) N&S amortization inequality for lossless transform `T` over `N ≥ 1` instances; (2) A lossy quotient `q : R → Q` is decision-sufficient for `a_star : R → A` iff `∀ r1 r2, q r1 = q r2 → a_star r1 = a_star r2` (equivalently `ker(q) ⊆ ~_dec`).
- **Dependencies:** `OrderedField K`, `natCast`.
- **Informal Proof:** Algebraic rearrangement for (1); direct functional factorization through quotient `q` for (2).
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_C2_transform_amortization
    {K : Type u} [OrderedField K]
    (saving c_enc M_T C_disc C_build : K) (N : Nat) (hN : 0 < N) :
    (C_disc + C_build < natCast N * (saving - c_enc - M_T) ↔
     c_enc + M_T + (C_disc + C_build) / natCast N < saving)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `saving=12, c_enc=2, M_T=1, C_disc+C_build=90`: break-even `N=10` (net `0`), `N=11` (net `+9`).
- **Counterexample to Stronger Claim:** Lossy quotient `sign(x1 - x2)` collides `(3, 1)` and `(2, 1)` on parity task `Task 2`.
- **Unresolved Proof Obligations:** Formalize the Pigeonhole bit-width lower bound `2^k < |Im(Sem)|` for lossless vs. lossy representations.

---

### 9. `NEON08-D1` — Six-Way Obstruction Taxonomy & Pairwise Separation Witnesses
- **Statement:** Over `K = Rat`, there exist explicit finite-dimensional witnesses proving: (1) `O2 ∧ ¬O1` (quadratic positive-definite stationary point), (2) `O1 ∧ ¬O3` (nonconvex 1D polynomial `theta^2 * (theta - 2)^2` at `theta = 1/2`, escaping globally to `theta = 2`), and (3) `O4 ∧ ¬O1 ∧ ¬O2 ∧ ¬O3`.
- **Dependencies:** `OrderedField K`, `CIE_FV02.MultiConstraint`, `CIE_FV02.NonlinearPreservation`.
- **Informal Proof:** Direct rational evaluation of polynomials and their exact derivatives at `theta = 1/2` and `theta = 2`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_D1_O1_without_O3_witness :
    let L_inc : Rat → Rat := fun t => (t * t) * ((t - 2) * (t - 2))
    let dL_inc : Rat → Rat := fun t => 2 * t * (t - 2) * (2 * t - 2)
    let L_new : Rat → Rat := fun t => -t
    (0 < dL_inc (1 / 2)) ∧ (L_inc 2 ≤ L_inc (1 / 2)) ∧ (L_new 2 < L_new (1 / 2))
```
- **Required Libraries:** `CIE_FV02.Foundations` (exact `Rat` computation).
- **Minimal Concrete Example:** Witness embedded in signature above (`dL_inc(1/2) = 3/2 > 0`, `L_inc(2) = 0 ≤ 9/16`, `L_new(2) = -2 < -1/2`).
- **Counterexample to Stronger Claim:** Refutes "Local Farkas infeasibility (O1) implies global infeasibility (O3)".
- **Unresolved Proof Obligations:** Formalize the complete implication lattice (`O5 → O3 → O2`) for abstract smooth functions with exact derivative interfaces.

---

### 10. `NEON08-D2` — Coordinate Reparameterization Invariance (O1) vs. Basis Alignment & Consolidation Expansion
- **Statement:** (1) For any invertible `J : Fin n → Fin n → K` (with inverse `J_inv`), Farkas first-order feasibility of `(g_inc, g_new)` is strictly equivalent to Farkas feasibility of `(J^T g_inc, J^T g_new)`. (2) Concrete `2 × 2` witness `Q^T H Q = diag(2000, 4)` collapses diagonal-preconditioned condition number from `500` to `1`. (3) Concrete rank consolidation + gated asymmetric channel yields exact `Δy_inc = 0` and `Δy_new ≠ 0`.
- **Dependencies:** `OrderedField K`, `matVec`, `matMul`, `matTrans`, `matId`, `dot`.
- **Informal Proof:** By adjoint identity `dot (matVec (matTrans J) g) d_tilde = dot g (matVec J d_tilde)`, setting `d = matVec J d_tilde` and `d_tilde = matVec J_inv d` gives an exact bijection of feasible cones.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_D2_farkas_invariance_under_reparam
    {K : Type u} [OrderedField K] {m n : Nat}
    (J J_inv : Fin n → Fin n → K)
    (hL : matMul J_inv J = matId n) (hR : matMul J J_inv = matId n)
    (g_inc : Fin m → Fin n → K) (g_new : Fin n → K) :
    (∃ d : Fin n → K, (∀ i, dot (g_inc i) d ≤ 0) ∧ dot g_new d < 0) ↔
    (∃ dt : Fin n → K,
      (∀ i, dot (matVec (matTrans J) (g_inc i)) dt ≤ 0) ∧
      dot (matVec (matTrans J) g_new) dt < 0)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `Q = [[1,1],[1,-1]]`, `H = [[501,499],[499,501]]`, `Q^T H Q = [[2000,0],[0,4]]`.
- **Counterexample to Stronger Claim:** Refutes "Smooth invertible reparameterization can eliminate O1 Farkas conflict".
- **Unresolved Proof Obligations:** Prove adjoint lemma `dot (matVec (matTrans A) u) v = dot u (matVec A v)` and `matVec (matMul A B) x = matVec A (matVec B x)` in `CIE_FV02.Foundations`.

---

### 11. `NEON08-D3` — Hard Capacity-Preservation Impossibility & Context-Lifting Escape
- **Statement:** If `x_new = vSum (fun i => vSmul (alpha i) (X i))` lies in the linear span of incumbent inputs `X : Fin m → Fin d → K` with target `y_new ≠ finSum (fun i => alpha i * y_inc i)`, then NO weight vector `w' : Fin d → K` satisfies both `∀ i, dot w' (X i) = y_inc i` and `dot w' x_new = y_new`.
- **Dependencies:** `OrderedField K`, `dot`, `vSum`, `vSmul`, `dot_vSum_right`, `dot_smul_right`.
- **Informal Proof:** Substitute `x_new = ∑ α_i X_i` into `dot w' x_new`, apply linearity (`dot_vSum_right`, `dot_smul_right`), substitute `dot w' (X i) = y_inc i`, contradicting `y_new ≠ ∑ α_i y_inc_i`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_D3_span_impossibility
    {K : Type u} [OrderedField K] {m d : Nat}
    (X : Fin m → Fin d → K) (y_inc alpha : Fin m → K)
    (x_new : Fin d → K) (y_new : K)
    (hspan : x_new = vSum (fun i => vSmul (alpha i) (X i)))
    (hconf : y_new ≠ finSum (fun i => alpha i * y_inc i)) :
    ¬ ∃ w' : Fin d → K, (∀ i, dot w' (X i) = y_inc i) ∧ dot w' x_new = y_new
```
- **Required Libraries:** `CIE_FV02.Foundations` (immediate 5-line proof!).
- **Minimal Concrete Example:** `X = [[1,0],[0,1]]`, `y_inc = [1, 2]`, `x_new = [1, 1]`, `y_new = 5` (contradicts `1 + 2 = 3 ≠ 5`); lifted to `d=3` with context bit `c`, `w = [1, 2, 2]` solves exactly.
- **Counterexample to Stronger Claim:** Works even for `m = 1 < d = 100` when `x_new = 2 * X_0` and `y_new ≠ 2 * y_0` (impossibility does NOT require `m = d`).
- **Unresolved Proof Obligations:** Add companion constructive theorem proving existence of exact lifted solution `w_lifted` on `Fin (d + 1)` whenever `c_inc = 0` and `c_new ≠ 0`.

---

### 12. `NEON08-E1` — Transport-Bandwidth vs. Passive-Orthogonality Paradox
- **Statement:** If hard block-diagonal masking enforces `matMul (matMul P_s W) P_r = 0`, then for any nonzero cross-phase target `T_star` (`∃ i j, T_star i j ≠ 0`), the squared Frobenius error `‖P_s W P_r - T_star‖_F^2` equals `‖T_star‖_F^2 > 0`; whereas unmasked directed transport `P_s W_dir P_r = T_star` coexists with exact storage orthogonality `matMul P_s P_r = 0`.
- **Dependencies:** `OrderedField K`, `matMul`, `finSum`, `sq_pos_of_ne_zero`.
- **Informal Proof:** Substituting `0` for `P_s W P_r` leaves `∑_{i,j} (0 - T_star i j)^2 = ∑_{i,j} (T_star i j)^2 > 0`. Constructive `4 × 4` witness exhibits `P_s P_r = 0` and `P_s W_dir P_r = T_star`.
- **Proposed Lean 4 Signature:**
```lean
def frobNormSq {K : Type u} [OrderedField K] {m n : Nat} (A : Fin m → Fin n → K) : K :=
  finSum (fun i => finSum (fun j => A i j * A i j))

theorem neon08_E1_hard_mask_irreducible_error
    {K : Type u} [OrderedField K] {d : Nat}
    (P_s W P_r T_star : Fin d → Fin d → K)
    (hmask : ∀ i j, matMul (matMul P_s W) P_r i j = 0)
    (hreq  : ∃ i j, T_star i j ≠ 0) :
    let diff : Fin d → Fin d → K := fun i j => matMul (matMul P_s W) P_r i j - T_star i j
    frobNormSq diff = frobNormSq T_star ∧ 0 < frobNormSq T_star
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `4 × 4` witness in `verify_neon08.py` (`W_hard`: err² = `2`, overlap = `0`; `W_dir`: err² = `0`, overlap = `0`, transport rank = `2`).
- **Counterexample to Stronger Claim:** Refutes "Zero subspace overlap (`P_s P_r = 0`) is sufficient for safe multi-phase composition".
- **Unresolved Proof Obligations:** Extend lower bound to partial rank-$k < r_{\text{req}}$ masks (requires singular value / Eckart-Young formalization in `Mathlib`, or exact rational diagonal-target witness in zero-dependency Lean).

---

### 13. `NEON08-E2` — Economic Geometry Selection Criterion
- **Statement:** Setting `alpha_tr = 0` in the geometry functional `J_geom` can strictly select a zero-transport geometry `G_hard` over a transport-preserving geometry `G_svd`, whereas setting `alpha_tr` above the coupling-compensation threshold strictly restores `J_geom(G_svd) > J_geom(G_hard)`.
- **Dependencies:** `OrderedField K`.
- **Informal Proof:** Linear inequality in `alpha_tr`: `J_geom(G_svd) - J_geom(G_hard) = Δ_base + alpha_tr * Δ_tr > 0 ↔ alpha_tr > -Δ_base / Δ_tr` (for `Δ_tr > 0`).
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_E2_transport_weight_threshold
    {K : Type u} [OrderedField K]
    (acc1 tr1 pl1 cp1 c1 acc2 tr2 pl2 cp2 c2 a_acc a_pl a_pres a_tr : K)
    (htr : tr1 < tr2)
    (h_thresh : (a_acc * (acc1 - acc2) + a_pl * (pl1 - pl2)
                 - a_pres * (cp1 - cp2) - (c1 - c2)) / (tr2 - tr1) < a_tr) :
    a_acc * acc1 + a_tr * tr1 + a_pl * pl1 - a_pres * cp1 - c1 <
    a_acc * acc2 + a_tr * tr2 + a_pl * pl2 - a_pres * cp2 - c2
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `verify_neon08.py` (`NEON08-E2`): naive picks `G_hard`, economic ranks `G_svd (20) > G_soft (18) > G_hard (5)`.
- **Counterexample to Stronger Claim:** OOD shift where `G_svd` has `tr = 0` while adaptive `G_soft` has `tr = 2` flips ranking to `G_soft > G_svd`.
- **Unresolved Proof Obligations:** Formalize the empirical Gramian sample-complexity concentration bound (requires probability / matrix Chernoff from `Mathlib` if lifted beyond deterministic Gramians).

---

### 14. `NEON08-F1` — Counterfactual Justification Under Misspecification & Invariant `γ_pp²`
- **Statement:** (1) Worst-case soundness: if `|V_hat - V_true| ≤ sigma + beta` for both `u*` and `u0`, and `V_hat(u*) - V_hat(u0) > C_pred + sigma(u*) + sigma(u0) + beta(u*) + beta(u0)`, then `V_true(u*) - V_true(u0) - C_pred > 0`. (2) Scale & orthogonal invariance: for `c ≠ 0` and `IsOrthogonal Q`, the squared projected-gradient ratio `gamma_pp_sq (c Q g_new) (c Q g_inc) = gamma_pp_sq g_new g_inc`.
- **Dependencies:** `OrderedField K`, `kAbs`, `IsOrthogonal`, `dot`, `normSq`, `matVec`.
- **Informal Proof:** Part (1) by `kAbs_le_iff`; Part (2) by `dot (matVec Q u) (matVec Q v) = dot u v` (from `Q^T Q = I`) and canceling `c * c ≠ 0`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_F1_worst_case_justification
    {K : Type u} [OrderedField K]
    (Vh1 Vt1 s1 b1 Vh0 Vt0 s0 b0 C_pred : K)
    (he1 : kAbs (Vh1 - Vt1) ≤ s1 + b1)
    (he0 : kAbs (Vh0 - Vt0) ≤ s0 + b0)
    (hgap : C_pred + s1 + s0 + b1 + b0 < Vh1 - Vh0) :
    0 < (Vt1 - Vt0) - C_pred

theorem neon08_F1_gamma_pp_orthogonal_scale_invariant
    {K : Type u} [OrderedField K] {n : Nat}
    (Q : Fin n → Fin n → K) (hQ : IsOrthogonal Q)
    (c : K) (hc : c ≠ 0) (gn gi : Fin n → K)
    (hgn : normSq gn ≠ 0) (hgi : normSq gi ≠ 0) :
    let projSq (u v : Fin n → K) :=
      normSq (vSub u (vSmul (dot u v / normSq v) v)) / normSq u
    projSq (vSmul c (matVec Q gn)) (vSmul c (matVec Q gi)) = projSq gn gi
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `gn=[3,4], gi=[1,0], c=3, Q=[[3/5,-4/5],[4/5,3/5]]`: `gamma_pp^2 = 16/25` before and after.
- **Counterexample to Stronger Claim:** Identical training loss curves `L_tr(t) = (1 - t/4)^2` with divergent incumbent losses `0` vs `16`.
- **Unresolved Proof Obligations:** Prove `dot_matVec_orthogonal : IsOrthogonal Q → dot (matVec Q u) (matVec Q v) = dot u v` in `CIE_FV02.Foundations`.

---

### 15. `NEON08-G1` — Super-Additive Knowledge Complementarity Criterion
- **Statement:** For `U_net = V + C_saved - I_ret - M_maint - Phi_cap`, the complementarity second-difference `Gamma(K, dK) = U_net(K∪dK) - U_net(K) - U_net(dK) + U_net(∅)` is strictly positive **iff** `Δ_int V + Δ_int C_saved > Δ_int I_ret + Δ_int M_maint + Δ_int Phi_cap`.
- **Dependencies:** `OrderedField K`.
- **Informal Proof:** Exact linearity of the 4-term alternating sum `f(11) - f(10) - f(01) + f(00)`.
- **Proposed Lean 4 Signature:**
```lean
def intDiff {K : Type u} [OrderedField K] (f00 f10 f01 f11 : K) : K :=
  f11 - f10 - f01 + f00

theorem neon08_G1_amplification_iff
    {K : Type u} [OrderedField K]
    (V00 V10 V01 V11 C00 C10 C01 C11 I00 I10 I01 I11 M00 M10 M01 M11 P00 P10 P01 P11 : K) :
    let U (v c i m p : K) := v + c - i - m - p
    0 < intDiff (U V00 C00 I00 M00 P00) (U V10 C10 I10 M10 P10)
                (U V01 C01 I01 M01 P01) (U V11 C11 I11 M11 P11) ↔
    intDiff I00 I10 I01 I11 + intDiff M00 M10 M01 M11 + intDiff P00 P10 P01 P11 <
    intDiff V00 V10 V01 V11 + intDiff C00 C10 C01 C11
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `3` encoders × `3` operators gives `Gamma = +81 > 0`.
- **Counterexample to Stronger Claim:** Cubic interference `I_ret(n) = n^3 / 4` makes adding the 6th operator yield `-97/4 < 0` (congestion turnaround).
- **Unresolved Proof Obligations:** Formalize the asymptotic turnaround existence lemma (`∀ A B > 0, ∃ n0 : Nat, ∀ n ≥ n0, A * n^2 < B * n^3`) over `Nat`/`Rat`.

---

### 16. `NEON08-H1` — Finite Recursive-Improvement Ceiling & Locked-Verifier Sustainability
- **Statement:** On any trajectory `V : Nat → K` bounded above by `V_max` (`∀ t, V t ≤ V_max`) where every strictly positive VRDI step satisfies `V (t + 1) ≥ V t + c_min` with `c_min > 0`, the number of consecutive strictly positive steps `K_steps` must satisfy `natCast K_steps * c_min ≤ V_max - V 0`.
- **Dependencies:** `OrderedField K`, `natCast`.
- **Informal Proof:** Induction on `K_steps` proves `V 0 + natCast K_steps * c_min ≤ V K_steps ≤ V_max`; subtract `V 0`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon08_H1_finite_vrdi_ceiling
    {K : Type u} [OrderedField K]
    (V : Nat → K) (V_max c_min : K) (K_steps : Nat)
    (hbound : ∀ t, V t ≤ V_max)
    (hstep  : ∀ t, t < K_steps → V t + c_min ≤ V (t + 1)) :
    natCast K_steps * c_min ≤ V_max - V 0
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Minimal Concrete Example:** `V_0 = 1, V_max = 10, c_min = 3/2` → `K_steps ≤ 6`.
- **Counterexample to Stronger Claim:** Unlocked verifier (`F2`) achieves self-reported `1` while true retention is `0`; rising investigative cost (`F5`, `C_inv(t) = 2^(t+1)`) turns net gain negative at `t = 4`.
- **Unresolved Proof Obligations:** Formalize the full coupled 4-condition sustainability predicate `(C1 ∧ C2 ∧ C3 ∧ C4)` connecting `B1`, `B4`, `A2`, `D2`, `G1`, and locked-verifier non-interference (`V_lock` independent of `M_t` state mutation).
