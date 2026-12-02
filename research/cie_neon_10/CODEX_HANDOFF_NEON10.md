# CIE-NEON10 — Codex Formal Verification Handoff Specification

**Status:** `PROPOSED_FOR_CODEX_NOT_LEAN_VERIFIED` — **None** of the `NEON10-*` theorems below have been kernel-checked in Lean 4 yet. Codex owns independent Lean 4 formalization, statement auditing, counterexample formalization, and kernel checking.  
**Target Lean Foundation:** Compatible with `CIE_FV02.Foundations` (`OrderedField K`, `Rat`, `Fin n`, `finSum`, `dot`, `normSq`, `kAbs`, `natCast`) in [Foundations.lean](file:///c:/dev/llm%20playground/research/cie_neon_glm01/lean/cie_fv02/CIE_FV02/Foundations.lean).  
**Machine-Readable Mirror:** [CODEX_NEON10_SPECS.json](file:///c:/dev/llm%20playground/research/cie_neon_10/CODEX_NEON10_SPECS.json)  
**Executable Witness Suite:** [verify_neon10.py](file:///c:/dev/llm%20playground/research/cie_neon_10/verify_neon10.py) (7/7 modules passed).

---

## Errata Patches to `CIE-NEON09` Specifications

- **`NEON09-ERR-1` (`NEON09-05`):** Restrict marginal passive telemetry `{p_i}` explicitly to **independent** filters (or unconditionally executed stages). For dependent short-circuit filters, formalize `NEON10-A1`'s exact censored interval `[J_min, J_max]` instead.
- **`NEON09-ERR-2` (`NEON09-10`):** Supplement `neon09_10_optimizer_history_pollution` with `NEON10-F1` below, capturing explicit AdamW bias correction `1 / (1 - b1^t)`, decoupled weight decay `-eta * lam * theta`, and **pure $v_t$ metric-warping pollution at $\beta_1 = 0$**.

---

## Principal `CIE-NEON10` Lean 4 Theorem Specifications (`NEON10-A1` .. `NEON10-G1`)

All signatures assume `import CIE_FV02.Foundations`, `open CIE_FV02`, and `{K : Type u} [OrderedField K]`.

### 1. `NEON10-A1` — Endogenous Two-Filter Counterfactual Cost Interval & Blind-Zone Identifiability
- **Statement:** For `cA, cB > 0`, `0 ≤ sAB ≤ sA < 1`, and censored `q ∈ [0, 1]`, let `J_cur = cA + sA * cB` and `J_BA(q) = cB + cA * (sAB + (1 - sA) * (1 - q))`. Then: (1) `J_min ≤ J_BA(q) ≤ J_max` where `J_min = cB + cA * sAB` and `J_max = cB + cA * (1 - sA + sAB)`; (2) `J_cur ≤ J_min ↔ cA * (1 - sAB) ≤ cB * (1 - sA)` (passively certified `A`-optimal); (3) `J_max < J_cur ↔ cB * (1 - sA) < cA * (sA - sAB)` (passively certified `B`-optimal); (4) exact `Rat` counterexample at `cA=1, cB=1, sA=1/2, sAB=1/4` gives `J_BA(1) = 5/4 < 3/2 = J_cur < 7/4 = J_BA(0)`.
- **Proposed Lean 4 Signature:**
```lean
def cfCostBA {K : Type u} [OrderedField K] (cA cB sA sAB q : K) : K :=
  cB + cA * (sAB + (1 - sA) * (1 - q))

theorem neon10_A1_endogenous_interval_and_certification
    {K : Type u} [OrderedField K] (cA cB sA sAB q : K)
    (hcA : 0 < cA) (hsA : sA < 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    let J_cur := cA + sA * cB
    let J_min := cB + cA * sAB
    let J_max := cB + cA * (1 - sA + sAB)
    (J_min ≤ cfCostBA cA cB sA sAB q ∧ cfCostBA cA cB sA sAB q ≤ J_max) ∧
    (J_cur ≤ J_min ↔ cA * (1 - sAB) ≤ cB * (1 - sA)) ∧
    (J_max < J_cur ↔ cB * (1 - sA) < cA * (sA - sAB))

theorem neon10_A1_prompt_counterexample :
    cfCostBA (1 : Rat) 1 (1 / 2) (1 / 4) 1 = 5 / 4 ∧
    cfCostBA (1 : Rat) 1 (1 / 2) (1 / 4) 0 = 7 / 4 ∧
    (1 : Rat) + (1 / 2) * 1 = 3 / 2
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Unresolved Obligations:** Generalize to `Fin k` polytope LP bounds `P_id(pi; O)` and prove dimension `2^k - 1 - k` over `Fin (2^k)`.

---

### 2. `NEON10-A2` — Stateful Shadow-Execution Bias Counterexample
- **Statement:** Concrete witness showing that if filter `A` mutates state `x ↦ kMax 0 x` upon rejecting `x0 = -1`, then post-mutation shadow evaluation `B(A_state(x0))` differs from true counterfactual `B(x0)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_A2_stateful_shadow_bias_witness :
    let x0 : Rat := -1
    let x_mut : Rat := kMax 0 x0
    (x0 ≠ 0) ∧ (x_mut = 0)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Unresolved Obligations:** Formalize abstract stateful-filter transition equivalence requiring pre-mutation snapshot `Sigma_0` for unbiased shadow probing.

---

### 3. `NEON10-B1` — Prior-Free Interval Stopping Certificate & Shadow Efficiency Factor
- **Statement:** (1) If `natCast N * (J_cur - J_min) ≤ c_probe + F_verif` and every counterfactual cost satisfies `J_min ≤ J_cf`, then for ANY environment in the identification polytope, `natCast N * (J_cur - J_cf) - (c_probe + F_verif) ≤ 0`. (2) For `0 ≤ sA < 1`, randomized perturbation probe count `m / (1 - sA)` exceeds selective shadow count `m` whenever `0 < sA` and `0 < m`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_B1_interval_stopping_certificate
    {K : Type u} [OrderedField K]
    (J_cur J_min J_cf c_probe F_verif : K) (N : Nat)
    (hmin : J_min ≤ J_cf)
    (hstop : natCast N * (J_cur - J_min) ≤ c_probe + F_verif) :
    natCast N * (J_cur - J_cf) - (c_probe + F_verif) ≤ 0

theorem neon10_B1_shadow_beats_perturbation
    {K : Type u} [OrderedField K] (m sA : K)
    (hm : 0 < m) (hs0 : 0 < sA) (hs1 : sA < 1) :
    m < m / (1 - sA)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `U_gap = 1/4, N = 30, cost = 8 → 7.5 < 8` (universal stop); Uniform EVCI `1/16` gives break-even `N = 160` for `m = 10` shadow probes; at `sA = 9/10`, perturbation wastes `10×` probes.
- **Unresolved Obligations:** Formalize continuous integral `EVCI_inf = (1/2) cA (1 - sA) (1 - q*)^2` (requires `Mathlib` Lebesgue/interval integration, or discrete rational Riemann-sum approximation in zero-dep Lean).

---

### 4. `NEON10-C1` — Subset DP Optimality & State-Dependent Cost Counterexample
- **Statement:** Concrete exact `Rat` counterexample proving that using marginal mean cost `E[cB] = 5` in the pure-filter DP predicts `A;B = 13/2 < 7 = B;A`, whereas true state-dependent costs (`cB(x0)=10, cB(x1)=0, cA=4`) satisfy `true_BA = 7 < 9 = true_AB`, and lifting to conditional cost `cB({A}) = 10` recovers the exact true costs.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_C1_state_dependent_cost_breaks_pure_dp :
    let pure_AB : Rat := 4 + (1 / 2) * 5
    let pure_BA : Rat := 5 + (1 / 2) * 4
    let true_AB : Rat := ((4 + 10) + 4) / 2
    let true_BA : Rat := ((10 + 4) + 0) / 2
    let lifted_AB : Rat := 4 + (1 / 2) * 10
    (pure_AB < pure_BA) ∧ (true_BA < true_AB) ∧ (lifted_AB = true_AB)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Unresolved Obligations:** Formalize inductive Bellman optimality of `V(S)` over `Finset (Fin k)` matching `min_{perm : Equiv.Perm (Fin k)} evalCost perm`, plus the connected-component and exchangeability quotient collapse theorems (`Mathlib.Data.Finset` recommended).

---

### 5. `NEON10-D1` — Zero Expressivity Expansion of Macro Encapsulation & 6-Cost Threshold
- **Statement:** (1) For any macro rule defined as a finite list `macro : List Rule` of existing rules in `G0`, every state reachable using `G0 ∪ {macro}` is already reachable by a finite list in `G0` (`Cl(A0, G0 ∪ {macro}) = Cl(A0, G0)`). (2) Exact 6-cost admission iff with `c_recog` and `c_match`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_D1_macro_zero_expressivity_expansion
    {Strat Rule : Type u} (applyRule : Rule → Strat → Strat)
    (macro : List Rule) (s0 : Strat)
    (steps : List (Option Rule)) : -- `none` invokes `macro`, `some r` invokes `r`
    ∃ flat : List Rule,
      steps.foldl (fun s o => match o with
        | some r => applyRule r s
        | none   => macro.foldl applyRule s) s0
      = flat.foldl applyRule s0
```
- **Required Libraries:** Lean 4 core (`List.flatMap` — 5-line exact proof!).
- **Example / Counterexample:** `C_disc_0=80, c_recog=4, c_match=6, D_branch=10, c_maint=2, amort=8 → q_crit = 1/4`.
- **Unresolved Obligations:** Add companion theorem proving strict expressive separation when L5 adds a rule outside `applyRule`'s closure.

---

### 6. `NEON10-E1` — Negative-Certificate Profitability & Hierarchical Index Threshold Improvement
- **Statement:** (1) Exact negative-certificate pruning iff. (2) Monotonicity of critical admission frequency: for `D_match > 0`, `c_ov ≥ 0`, if hierarchical index overhead `B_hier < B_flat` (`0 ≤ B_hier`), then `q_crit(B_hier) < q_crit(B_flat)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_E1_hierarchical_index_lowers_q_crit
    {K : Type u} [OrderedField K]
    (D_match c_ov B_hier B_flat : K)
    (hD : 0 < D_match) (hcov : 0 ≤ c_ov) (hBh : 0 ≤ B_hier)
    (hlt : B_hier < B_flat) (hcov_lt : c_ov < D_match) :
    (B_hier + c_ov) / (D_match + B_hier) < (B_flat + c_ov) / (D_match + B_flat)
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `G=64, B=8, b_act=8 → B_hier=11 < 64=B_flat`, dropping `q_crit` from `69/164` to `16/111`; note condition `c_ov < D_match` is **necessary** (if `c_ov ≥ D_match`, `q_crit ≥ 1` so neither library can admit the operator!).
- **Unresolved Obligations:** Formalize the routing-collision turnaround where `c_route(B) + b_act + c_val` eventually crosses `D_match`.

---

### 7. `NEON10-F1` — Full AdamW 3-Channel Pollution & Pure $v_t$ Pollution at $\beta_1 = 0$
- **Statement:** (1) Exact algebraic verification of full AdamW with bias correction and decoupled weight decay (`delta_0_clean = -1/5 ≤ 0`, `delta_0_poll = +4/5 > 0`). (2) Exact rational proof of **pure $v_t$ metric-warping pollution at $\beta_1 = 0, \lambda = 0$**: clean diagonal preconditioner `[1, 1]` yields `g_inc^T delta_clean = 0`, whereas un-rolled-back `v_t` (`v_next = [1, 25/16]`, exact `sqrt = [1, 5/4]`) yields `g_inc^T delta_poll = +1/5 > 0`!
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_F1_pure_vt_pollution_at_beta1_zero :
    let b2 : Rat := 3 / 4
    let v_poll_1 : Rat := b2 * 1 + (1 - b2) * (2 * 2)
    let v_next_1 : Rat := b2 * v_poll_1 + (1 - b2) * (1 * 1)
    let d_poll_1 : Rat := 5 / 4
    (v_next_1 = d_poll_1 * d_poll_1) ∧
    ((1 : Rat) * (1 / 1) + 1 * (-1 / 1) = 0) ∧
    (0 < (1 : Rat) * (1 / 1) + 1 * (-1 / d_poll_1))
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Unresolved Obligations:** Formalize the general `n`-dimensional 3-channel AdamW pollution decomposition identity over `Fin n → K` (passing explicit rational/real square-root witness `d_i * d_i = v_hat_i`) AND the Split-Transaction frame-isolation theorem (`W(K_dev) ∩ R(Step_exec) = ∅`).

---

### 8. `NEON10-G1` — Recursive Investigative Improvement N&S Net-Value Criterion
- **Statement:** Over `T` unfamiliar tasks with full per-task costs `C_tot_0, C_tot_1 : Fin T → K` (explicitly summing telemetry, shadow probing, transactional rollback, library lookup/maint, and execution), `I1` strictly beats `I0` after paying `F_build + C_verif` **iff** `F_build + C_verif < finSum (fun r => C_tot_0 r - C_tot_1 r)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon10_G1_recursive_investigative_iff
    {K : Type u} [OrderedField K] {T : Nat}
    (C_tot_0 C_tot_1 : Fin T → K) (F_build C_verif : K) :
    (F_build + C_verif + finSum C_tot_1 < finSum C_tot_0 ↔
     F_build + C_verif < finSum (fun r => C_tot_0 r - C_tot_1 r))
```
- **Required Libraries:** `CIE_FV02.Foundations` (immediate via `finSum_add`/`finSum_neg`).
- **Unresolved Obligations:** Couple `C_tot_1` explicitly to the 5 impossibility regimes (`I1`–`I5`) and non-interference of immutable `V_lock`.
