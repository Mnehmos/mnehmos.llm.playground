# CIE-NEON09 — Codex Formal Verification Handoff Specification

**Status:** `PROPOSED_FOR_CODEX_NOT_LEAN_VERIFIED` — **None** of the `NEON09-*` theorems below have been kernel-checked in Lean 4 yet. Codex owns independent formalization, auditing, counterexample formalization, and kernel verification.  
**Target Lean Foundation:** Compatible with `CIE_FV02.Foundations` (`OrderedField K`, `Rat`, `Fin n`, `finSum`, `dot`, `normSq`, `kAbs`, `natCast`) in [Foundations.lean](file:///c:/dev/llm%20playground/research/cie_neon_glm01/lean/cie_fv02/CIE_FV02/Foundations.lean).  
**Machine-Readable Mirror:** [CODEX_NEON09_SPECS.json](file:///c:/dev/llm%20playground/research/cie_neon_09/CODEX_NEON09_SPECS.json)  
**Exact-Rational Witness Suite:** [verify_neon09.py](file:///c:/dev/llm%20playground/research/cie_neon_09/verify_neon09.py) (10/10 modules passed).

---

## Part 0: Errata Patches to `CIE-NEON-08` Specifications Before Extending

Before formalizing `NEON08` modules, Codex should apply these exact statement refinements (all audited in `CIE_NEON_09_STRATEGY_ALGEBRA.md` Section 0):
- **`NEON08-ERR-1` (`NEON08-B1`):** Replace `F_build` with `C_search + F_verif`, and restrict Part 2 ("conditional cannot beat oracle") explicitly to **state-free top-level selectors** (`pi : Fin h → Fin (a + 1)`), not mid-execution prefix-sharing branches.
- **`NEON08-ERR-2` (`NEON08-B3`):** Do **not** formalize a claim that safe-only single-atom sequential LOAO is universally globally optimal (refuted by our exact 3-atom witness in `verify_neon09.py`). Restrict optimality to bounded-order / separable-interaction subgraphs (`NEON09-03`).
- **`NEON08-ERR-5` (`NEON08-H1` F1):** State `neon08_H1_finite_vrdi_ceiling` explicitly on **cumulative gross headroom** `V_gross` (for unamortized verification floor `c_min`), or on **fixed total budget** `R_tot` (`K_steps * c_min ≤ R_tot`), rather than claiming *net* utility jumps by `≥ c_min` per step.
- **`NEON08-ERR-6` (`NEON08-D2`):** Scope orthogonal parameter rotation `Q` explicitly to quadratic/linearized blocks (`W_Q^T W_K`, `W_O W_V`, linear readouts), noting elementwise nonlinear layers admit only positive-diagonal-permutation symmetries.

---

## Part 1: Principal `CIE-NEON09` Lean 4 Theorem Specifications (`NEON09-01` .. `NEON09-12`)

All signatures assume `import CIE_FV02.Foundations`, `open CIE_FV02`, and `{K : Type u} [OrderedField K]`.

### 1. `NEON09-01` — Short-Circuit Expected Cost & Cache Expected Cost Composition
- **Statement:** Exact operational cost identities for short-circuit sequence `scCost c1 p1 c2 = c1 + (1 - p1) * c2` and keyed caching `memoCost c_e f_dup c_lk c_st c_m = c_lk + c_m + (1 - f_dup) * (c_e + c_st)`.
- **Proposed Lean 4 Signature:**
```lean
def scCost {K : Type u} [OrderedField K] (c1 p1 c2 : K) : K :=
  c1 + (1 - p1) * c2

def memoCost {K : Type u} [OrderedField K] (c_e f_dup c_lk c_st c_m : K) : K :=
  c_lk + c_m + (1 - f_dup) * (c_e + c_st)

theorem neon09_01_scCost_lt_unconditional
    {K : Type u} [OrderedField K] (c1 p1 c2 : K)
    (hp : 0 < p1) (hc2 : 0 < c2) :
    scCost c1 p1 c2 < c1 + c2
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `c1=2, p1=3/4, c2=20 → scCost = 7 < 22`; if `p1 = 0` (never fails), `scCost = c1 + c2` (no saving).
- **Unresolved Obligations:** Lift from 2-step scalar formula to inductive AST `StratTerm` with distribution `Fin h → K`.

---

### 2. `NEON09-02` — Bernstein Frame-Disjointness Soundness for Reorder, Factor & Dedup
- **Statement:** On state maps `S := Fin v → Val`: (1) if `e1` only reads `R1` and writes `W1`, `e2` only reads `R2` and writes `W2`, and `W1 ∩ R2 = W2 ∩ R1 = W1 ∩ W2 = ∅`, then `e2 (e1 s) = e1 (e2 s)` for all `s`; (2) if `e0` writes disjoint from `R(p)`, hoisting `e0` past `If(p, ...)` preserves semantics; (3) if `e` is idempotent and `W(S) ∩ R(e) = ∅`, then `e (S (e s)) = S (e s)` on all `e`-outputs.
- **Proposed Lean 4 Signature:**
```lean
structure FrameOp (v : Nat) (Val : Type u) where
  fn : (Fin v → Val) → (Fin v → Val)
  R  : Fin v → Prop
  W  : Fin v → Prop
  frame : ∀ s i, ¬ W i → fn s i = s i
  dep   : ∀ s1 s2 i, (∀ j, R j → s1 j = s2 j) → W i → fn s1 i = fn s2 i

theorem neon09_02_bernstein_reorder_sound
    {v : Nat} {Val : Type u} (e1 e2 : FrameOp v Val)
    (h12 : ∀ i, ¬ (e1.W i ∧ e2.R i))
    (h21 : ∀ i, ¬ (e2.W i ∧ e1.R i))
    (hww : ∀ i, ¬ (e1.W i ∧ e2.W i))
    (s : Fin v → Val) :
    e2.fn (e1.fn s) = e1.fn (e2.fn s)
```
- **Required Libraries:** Lean 4 core (zero external deps!).
- **Example / Counterexample:** Verified in `verify_neon09.py` for all 6 transforms (e.g., `W(e1) ∩ R(e3) = {x}` breaks commutativity: `(4,8,7) ≠ (4,6,7)`; hoisting `e1` past `p(s) = (x==3)` flips branch `17 ≠ -3`).
- **Unresolved Obligations:** Add companion `neon09_02_factor_sound`, `neon09_02_dedup_sound`, and `neon09_02_cache_key_sound` on `FrameOp`.

---

### 3. `NEON09-03` — Rewrite Composition Interference & Exact $k=2$ vs. $k=3$ Filter Correlation Threshold
- **Statement:** (1) For ANY joint distribution over 2 filters `(f1, f2)`, `E[f1 ;_sc f2] - E[f2 ;_sc f1] = p2 * c1 - p1 * c2` is strictly independent of joint correlation `P(fail1 ∧ fail2)`. (2) For `k = 3` filters, explicit finite 8-state witness proves correlated optimal order `(f1; f3; f2)` (`15/4`) strictly beats marginal Smith sort `(f1; f2; f3)` (`9/2`). (3) Cache-vs-specialization interference witness proves `I_rw = +10 > 0` with `J(tau2 ∘ tau1) = 17 > max(15, 12)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_03_two_filter_correlation_invariance
    {K : Type u} [OrderedField K] {h : Nat}
    (mu : Fin h → K) (f1 f2 : Fin h → Bool) (c1 c2 : K) :
    let e12 := finSum (fun i => mu i * (c1 + if f1 i then 0 else c2))
    let e21 := finSum (fun i => mu i * (c2 + if f2 i then 0 else c1))
    let p1  := finSum (fun i => if f1 i then mu i else 0)
    let p2  := finSum (fun i => if f2 i then mu i else 0)
    e12 - e21 = p2 * c1 - p1 * c2
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** 8-input `Rat` witness (`f1=f2={0,1,2,3}`, `f3={4,5,6}`, costs `2, 2, 3`) proves `15/4 < 9/2`.
- **Unresolved Obligations:** Formalize the 8-input `k=3` counterexample (`Fin 8`) and the disjoint-subgraph zero-interference theorem (`I_rw = 0`).

---

### 4. `NEON09-04` — Search-Inclusive Ceiling Escape & Adjacent Smith-Rule Swap Identity
- **Statement:** (1) N&S search-inclusive dominance over omniscient oracle across `N > 0` episodes. (2) Exact Smith-rule adjacent swap identity `scCost c1 p1 c2 - scCost c2 p2 c1 = p2 * c1 - p1 * c2`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_04_search_inclusive_escape_iff
    {K : Type u} [OrderedField K]
    (J_ora J_exec c_maint p_fb D_fb C_search F_verif : K) (N : Nat) (hN : 0 < N) :
    (C_search + F_verif + natCast N * (J_exec + c_maint + p_fb * D_fb) < natCast N * J_ora ↔
     (C_search + F_verif) / natCast N < (J_ora - J_exec) - c_maint - p_fb * D_fb)

theorem neon09_04_smith_swap_identity
    {K : Type u} [OrderedField K] (c1 p1 c2 p2 : K) :
    scCost c1 p1 c2 - scCost c2 p2 c1 = p2 * c1 - p1 * c2
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `cA=10, pA=1/5, cB=2, pB=3/5 → swap = 28/5`; guided (`C_search=12`) wins `+30`, unguided (`C_search=80`) loses `-38` at `N=10`.
- **Unresolved Obligations:** Prove global optimality of descending `p_i / c_i` ordering across arbitrary `Fin k` permutations via adjacent-inversion induction.

---

### 5. `NEON09-05` — Exact Caching Break-Even Threshold
- **Statement:** For `c_e + c_st > 0`, caching step `e` strictly beats recomputation (`memoCost < c_e`) **iff** `f_dup > (c_lk + c_st + c_m) / (c_e + c_st)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_05_cache_breakeven_iff
    {K : Type u} [OrderedField K] (c_e f_dup c_lk c_st c_m : K)
    (hden : 0 < c_e + c_st) :
    memoCost c_e f_dup c_lk c_st c_m < c_e ↔
    (c_lk + c_st + c_m) / (c_e + c_st) < f_dup
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `c_e=20, c_lk=2, c_st=4, c_m=1 → f_crit = 7/24`; `f=1/3` saves `+1`, `f=1/4` loses `-1`.
- **Unresolved Obligations:** Add Hoeffding passive-telemetry sample-complexity bound (requires `Mathlib` probability if formalized beyond deterministic exact telemetry).

---

### 6. `NEON09-06` — Black-Box Uniform Search Lower Bound
- **Statement:** For any deterministic query sequence inspecting `q` distinct elements of `Fin M` (`0 < M`), the fraction of needles hit is `q / M`; hence achieving hit probability `≥ 1/2` requires `2 * q ≥ M` (total cost `≥ (M / 2) * c_eval`).
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_06_blackbox_needle_lower_bound
    {K : Type u} [OrderedField K] (q M : Nat) (hM : 0 < M)
    (hprob : (1 : K) / (1 + 1) ≤ natCast q / natCast M) :
    natCast M ≤ (1 + 1) * natCast q
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** For `k=8` filters, `M = 8! = 40320 → q ≥ 20160`, vs. `24` comparisons via telemetry-guided Smith sort.
- **Unresolved Obligations:** Connect `q` to an explicit `List (Fin M)` of evaluated candidate indices without duplicates (`List.Nodup`) and Yao's minimax averaging lemma over finite distributions.

---

### 7. `NEON09-07` — Operational Shift Margin Generalization Bound
- **Statement:** If `|p1' - p1| ≤ dp`, `|p2' - p2| ≤ dp`, `|c1' - c1| ≤ dc`, `|c2' - c2| ≤ dc`, `0 ≤ c1, c2 ≤ C_max`, `0 ≤ p1, p2 ≤ 1`, and `2 * C_max * dp + 2 * dc + 2 * dp * dc < p2 * c1 - p1 * c2`, then `0 < p2' * c1' - p1' * c2'`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_07_operational_shift_margin
    {K : Type u} [OrderedField K]
    (c1 p1 c2 p2 c1' p1' c2' p2' C_max dp dc : K)
    (hc1 : 0 ≤ c1 ∧ c1 ≤ C_max) (hc2 : 0 ≤ c2 ∧ c2 ≤ C_max)
    (hp1 : 0 ≤ p1 ∧ p1 ≤ 1)     (hp2 : 0 ≤ p2 ∧ p2 ≤ 1)
    (hdp : 0 ≤ dp) (hdc : 0 ≤ dc)
    (h1p : kAbs (p1' - p1) ≤ dp) (h2p : kAbs (p2' - p2) ≤ dp)
    (h1c : kAbs (c1' - c1) ≤ dc) (h2c : kAbs (c2' - c2) ≤ dc)
    (hmargin : (1 + 1) * C_max * dp + (1 + 1) * dc + (1 + 1) * dp * dc < p2 * c1 - p1 * c2) :
    0 < p2' * c1' - p1' * c2'
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `M1 = 38/5 > 26/5 → M2_worst = 47/10 > 0`; flipped selectivity (`p1'=4/5, p2'=1/10`) yields `M2_bad = -3/5 < 0`.
- **Unresolved Obligations:** Handle edge case when `p2 - dp < 0` or `c1 - dc < 0` cleanly (either via `0 ≤ p2', c1'` hypothesis or exact identity expansion `(p2 + Δp2)(c1 + Δc1) - (p1 + Δp1)(c2 + Δc2)` using `kAbs_mul`!). Note: the exact identity expansion works WITHOUT needing `0 ≤ p2 - dp`!

---

### 8. `NEON09-08` — Historical Constraint Reuse Profitability Iff
- **Statement:** Reuse cost `c_lk + c_chk + gamma * C_fresh + p_stale * C_rec < C_fresh` **iff** `c_lk + c_chk + p_stale * C_rec < (1 - gamma) * C_fresh`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_08_reuse_profitability_iff
    {K : Type u} [OrderedField K]
    (C_fresh gamma c_lk c_chk p_stale C_rec : K) :
    c_lk + c_chk + gamma * C_fresh + p_stale * C_rec < C_fresh ↔
    c_lk + c_chk + p_stale * C_rec < (1 - gamma) * C_fresh
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** Indexed reuse (`25.5 < 100`) vs. bloated unindexed stale reuse (`107.5 > 100`).
- **Unresolved Obligations:** Add contraction lemma showing `k` independent binary constraints reduce surviving finite set size `|H|` by `≤ 2^(-k)`.

---

### 9. `NEON09-09` — Grammar-Invariant Expressive Lower Bound
- **Statement:** If every rewrite `tau ∈ G0` preserves invariant `I_min ≤ cost(S)`, then every finite derivation `w : List G0` satisfies `I_min ≤ cost(apply w S)`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_09_grammar_closure_lower_bound
    {K : Type u} [OrderedField K] {Strat Rule : Type v}
    (cost : Strat → K) (applyRule : Rule → Strat → Strat) (I_min : K)
    (hpres : ∀ (r : Rule) (s : Strat), I_min ≤ cost s → I_min ≤ cost (applyRule r s)) :
    ∀ (w : List Rule) (s : Strat),
      I_min ≤ cost s → I_min ≤ cost (w.foldl (fun st r => applyRule r st) s)
```
- **Required Libraries:** Lean 4 core + `CIE_FV02.Foundations`.
- **Example / Counterexample:** `Reorder/Dedup` grammar preserves `4 * 5 = 20` on unique keys; synthesized fused operator achieves `7 < 20`.
- **Unresolved Obligations:** Formalize the concrete `Reorder/Dedup` AST rules preserving unique-key cardinality.

---

### 10. `NEON09-10` — Optimizer-History Pollution Theorem (Refuting Weight-Only Rollback!)
- **Statement:** Under Adam first-moment update `m_poll = b1 * m0 + (1 - b1) * g_bad` and subsequent step `m_next = b1 * m_poll + (1 - b1) * g_good` with `delta = -eta * m_next`, if `m0 = vZero`, `dot g_inc g_good = 0`, `0 < eta`, `0 < b1 < 1`, and `dot g_inc g_bad < 0`, then `0 < dot g_inc delta` (strict incumbent preservation breach despite `g_good ⊥ g_inc`!).
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_10_optimizer_history_pollution
    {K : Type u} [OrderedField K] {n : Nat}
    (g_inc g_bad g_good : Fin n → K) (eta b1 : K)
    (heta : 0 < eta) (hb1 : 0 < b1) (hb1_lt : b1 < 1)
    (horth : dot g_inc g_good = 0)
    (hbad  : dot g_inc g_bad < 0) :
    let m_poll := vSmul (1 - b1) g_bad
    let m_next := vAdd (vSmul b1 m_poll) (vSmul (1 - b1) g_good)
    let delta  := vSmul (-eta) m_next
    0 < dot g_inc delta
```
- **Required Libraries:** `CIE_FV02.Foundations` (clean algebraic proof via `dot_smul_right`, `dot_add_right`, `mul_pos`!).
- **Example / Counterexample:** `g_inc=[1,0], g_bad=[-4,0], g_good=[0,-2], b1=1/2, eta=1`: clean full rollback gives `0 ≤ 0`; weight-only rollback gives `+1 > 0`!
- **Unresolved Obligations:** Generalize to nonzero `m0` and diagonal adaptive preconditioner `M_t = diag(1 / (sqrt(v_t) + eps))` (`v_t` pollution!).

---

### 11. `NEON09-11` & `NEON09-12` — Meta-Constructor Recursion & Operator-Admission Threshold
- **Statement (`NEON09-12`):** For `D_match + D_branch > 0`, admitting operator `omega` strictly improves expected cost (`q * D_match - (1 - q) * D_branch - c_m - F_amort > 0`) **iff** `(D_branch + c_m + F_amort) / (D_match + D_branch) < q`.
- **Proposed Lean 4 Signature:**
```lean
theorem neon09_12_operator_admission_threshold_iff
    {K : Type u} [OrderedField K]
    (q D_match D_branch c_m F_amort : K)
    (hden : 0 < D_match + D_branch) :
    0 < q * D_match - (1 - q) * D_branch - c_m - F_amort ↔
    (D_branch + c_m + F_amort) / (D_match + D_branch) < q
```
- **Required Libraries:** `CIE_FV02.Foundations`.
- **Example / Counterexample:** `D_match=100, D_branch=20, c_m=2, F_amort=3 → q_crit = 5/24`; `q=1/2` gives `+35`, `q=1/10` gives `-13`, decaying `q_i = 2^(-i)` triggers grammar bloat at `i = 3`.
- **Unresolved Obligations:** Add `neon09_11_meta_constructor_dominance` summing heterogeneous per-task costs over `Fin T` via `finSum`.
