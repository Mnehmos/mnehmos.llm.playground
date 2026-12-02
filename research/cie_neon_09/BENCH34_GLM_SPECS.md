# CIE-NEON09 — Constructive Implementation Specifications for BENCH34 & GLM 5.4

**Status:** `[PROSPECTIVE — NOT EXECUTED]` — Designed to translate `NEON09-01` through `NEON09-12` directly into executable autonomous discovery protocols for **BENCH34** (making BENCH33's researcher-designed operational reorganizations autonomously discoverable!) and **GLM 5.4** (transactional optimizer-state-safe strategy synthesis).

---

## 1. BENCH34 Protocol `B34-EXP-01` — Autonomous Telemetry-Guided Operational Reorganization (`NEON09-02`, `09-04`, `09-05`, `09-06`)

**Objective:** Replace BENCH33's *researcher-designed* operational reorganization with an **autonomous rewrite synthesizer** that discovers an equal-or-better procedure purely from passive operational telemetry, beating the retrospective oracle over $\mathcal{A}_0$ **after charging all search and verification costs**.

- **Required Observations (Passive Telemetry, Zero Off-Policy Probes):** Per-stage scalars `{c_hat_i, p_hat_i}` ($2k$ numbers), pairwise conditional rejection matrix `{p_hat_{j|i}}` ($k^2$ numbers for $k \ge 3$ correlated filters), repeat-key hit ratio `f_dup(e)`, and static read/write sets `(R(e), W(e))`.
- **Minimal Construction:** Add a 4-stage **Autonomous Rewrite Compiler** on top of BENCH33's strategy DAG:
  1. **Soundness Gate (`NEON09-02`):** Verify Bernstein disjointness (`W1 ∩ R2 = W2 ∩ R1 = W1 ∩ W2 = ∅`), idempotence, and cache-key sufficiency before scoring any candidate rewrite.
  2. **Telemetry Scorer (`NEON09-04/05`):** Rank independent filter swaps by descending `p_hat_i / c_hat_i` (greedy conditional `p_hat(i | prefix) / c_hat_i` when pairwise correlation exceeds threshold), and enable `Memo(e, key)` iff `f_dup(e) > (c_lk + c_st + c_m) / (c_e + c_st)`.
  3. **Interference Screen (`NEON09-03`):** Estimate pairwise interaction residual `I_rw(tau1, tau2)` before composing caching with specialization/reordering; drop any pair with `J(tau2 ∘ tau1) > min(J(tau1), J(tau2))`.
  4. **Economic Gate (`NEON09-04/06`):** Commit synthesized strategy `sigma*` only if estimated `N * (S_const - c_maint) > C_search + F_verif`.
- **Matched Controls:**
  1. `CTRL-BENCH33-ORACLE`: Retrospective oracle selector over the original strategy set $\mathcal{A}_0$.
  2. `CTRL-BENCH33-HUMAN`: Researcher-designed BENCH33 reorganization (upper benchmark).
  3. `CTRL-UNGUIDED-SEARCH`: Random/BFS search over $\mathcal{G}_0$ without passive telemetry (tests `NEON09-06` search-cost impossibility!).
  4. `CTRL-NAIVE-COMPOSE`: Apply all individually profitable rewrites without `I_rw` interference screening (tests `NEON09-03`!).
- **Preservation & Qualification Criteria:** 100% semantic equivalence on sealed test instances; total cost `(C_search + F_verif + N * J_exec(sigma*))` strictly beats `CTRL-BENCH33-ORACLE` AND `CTRL-UNGUIDED-SEARCH` across `N` test episodes.

---

## 2. BENCH34 Protocol `B34-EXP-02` — Indexed Historical Constraint Reuse & Shift-Gated Generalization (`NEON09-07`, `09-08`, `09-12`)

**Objective:** Make BENCH33's historical constraint reuse autonomous, shift-safe across unfamiliar environments, and immune to unindexed bloat & grammar-bloat collapse.

- **Required Observations:** Constraint signature hash `sig_r`, verification cost `c_check`, contraction ratio `gamma_prune`, stale-rejection rate `p_stale`, empirical applicability frequency `q_omega` for candidate macro-operators.
- **Minimal Construction:**
  1. **Trie/Hash-Indexed Constraint Store $\mathcal{H}_t$ (`NEON09-08`):** Enforce $O(\log M_t)$ lookup + pre-use validity check + automatic eviction when `(1 - gamma_prune) * C_fresh ≤ c_lookup(M_t) + k_hit * c_check + p_stale * C_recover`.
  2. **Warm-Start Shift Guard (`NEON09-07`):** Transplant source rewrites to unfamiliar environment $\mathcal{E}_2$ as **uncommitted priors**; revert immediately if passive telemetry violates `M1 > 2 C_max delta_p + 2 delta_c + 2 delta_p delta_c` (preventing sound-but-harmful negative transfer!).
  3. **Threshold-Gated Macro Admission (`NEON09-12`):** Promote recurring depth-$L$ rewrite subgraphs to atomic operators in $\mathcal{G}_{t+1}$ **only if** held-out applicability frequency satisfies `q_omega > q_crit`; evict any operator whose rolling frequency drops below `q_crit`.
- **Matched Controls:**
  1. `CTRL-UNINDEXED-BLOAT`: Linear-scan historical store with zero eviction (`NEON09-08` turnaround test).
  2. `CTRL-BLIND-TRANSFER`: Lock source rewrites on selectivity-flipped $\mathcal{E}_2$ (`NEON09-07` negative-transfer test).
  3. `CTRL-UNPRUNED-GRAMMAR`: Admit every macro-operator regardless of `q_omega` (`NEON09-12` grammar-bloat collapse test).
- **Qualification Criteria:** Strictly lower cumulative acquisition + search cost than fresh discovery AND all 3 controls across a multi-environment sequence including at least one selectivity-flipped unfamiliar environment.

---

## 3. GLM 5.4 Protocol `GLM-EXP-09-01` — Full Transactional Rollback $(\theta, m, v)$ vs. Weight-Only Rollback Pollution (`NEON09-10`)

**Objective:** Experimentally verify the **Optimizer-History Pollution Theorem** (`NEON09-10`) on GLM 5.4's persistent AdamW training loop during autonomous strategy micro-probing, and measure exact overhead savings of sparse subspace journaling.

- **Required Observations:** Full AdamW state $(\theta_t, m_t, v_t, t)$, post-probe incumbent retention `R_inc`, inner product `g_inc^T delta_tot` on the step immediately following an aborted probe, and snapshot/restore latency & memory bytes.
- **Minimal Construction:** Wrap GLM 5.4's micro-probe evaluator (`EXP-NEON08-01` LOAO / rewrite candidate testing) in `Txn(sigma_cand, Sigma_t, V_lock)`:
  - Variant A (`TXN-FULL`): Snapshot & restore complete $(\theta_t, m_t, v_t, t, \mathcal{B}_t)$ (`3 × 95,751 ≈ 287K` floats).
  - Variant B (`TXN-SPARSE`): Snapshot & restore ONLY touched reclaimed-slot / LoRA coordinates $I_{\text{touch}}$ (`< 5K` floats).
- **Matched Control (`CTRL-WEIGHT-ONLY`):** Restore **only** $\theta_t$ after an aborted unsafe candidate probe, leaving AdamW `state[p]['exp_avg']` ($m_t$) and `exp_avg_sq` ($v_t$) mutated!
- **Expected Causal Outcome:** Immediately after an aborted unsafe probe, running a known-safe incumbent-orthogonal step causes measurable incumbent loss spike (`g_inc^T delta > 0`) under `CTRL-WEIGHT-ONLY` (`NEON09-10`), whereas `TXN-FULL` and `TXN-SPARSE` maintain exact zero leakage (`R_inc ≥ 0.95`), with `TXN-SPARSE` cutting checkpoint overhead by `≥ 10×`.
- **Qualification Criteria:** Statistically significant retention drop in `CTRL-WEIGHT-ONLY` vs. `TXN-FULL` across `≥ 5` seeds; exact bit-for-bit trajectory match between `TXN-FULL` post-abort and an unprobed clean baseline.

---

## 4. GLM 5.4 Protocol `GLM-EXP-09-02` — Locked-Verifier Level-2/4 Strategy-Constructor Meta-Improvement (`NEON09-09`, `09-11`, `09-12`)

**Objective:** Test genuine **Level-2/Level-4 recursive improvement** of the strategy-construction mechanism itself on GLM 5.4 under strict total-compute parity and immutable locked verification $\mathcal{V}_{\text{lock}}$.

- **Required Observations:** Per-task discovery cost `C_disc`, transactional cost `c_txn`, execution cost `J_exec`, meta-construction + verification cost `F_meta + C_verif`, and held-out unfamiliar task accuracy at `≥ 95%` sealed incumbent retention.
- **Minimal Construction:** Compare constructor $\mathcal{C}_0$ (flat grammar search over atomic developmental toggles) against upgraded constructor $\mathcal{C}_1$ (encapsulating recurring safe pipelines like `Consolidate ; AsymmetricNullspace ; PreservingAdamW` into a single `q_omega > q_crit`-gated macro-operator + passive telemetry pre-ranking).
- **Matched Controls:**
  1. `CTRL-C0-BASE`: Original constructor $\mathcal{C}_0$ on the exact same held-out future tasks $\tau_1, \dots, \tau_T$.
  2. `CTRL-L0-MATCHED`: Level-0 ordinary training given identical total FLOP budget (including `F_meta + C_verif`).
- **Qualification Criteria:** Cumulative net developmental cost of $\mathcal{C}_1$ (charging `F_meta + C_verif + sum(c_txn + c_maint)`) strictly beats both `CTRL-C0-BASE` and `CTRL-L0-MATCHED` on held-out tasks $\tau_1, \dots, \tau_T$ while satisfying `R_inc ≥ 0.95` on every task under immutable $\mathcal{V}_{\text{lock}}$.
