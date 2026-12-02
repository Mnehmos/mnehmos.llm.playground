# CIE-NEON10 — Decisive Experimental Specifications for Neural Processor / BENCH34, Agent L & GLM 5.4

**Status:** `[PROSPECTIVE — NOT EXECUTED]` — Each protocol below is a **decisive experiment** engineered to cleanly separate competing mathematical explanations for `NEON10-A1` through `NEON10-G1` under matched total resource budgets and immutable locked verification.

---

## Experiment `EXP-NEON10-01` — Endogenous Blind-Zone Detection & Selective Shadow Probing vs. Perturbation (`NEON10-A1`, `A2`, `B1`)

**Target Platform:** Constructed Neural Processor / `BENCH34`.  
**Competing Hypotheses Separated:** *(H1)* Passive telemetry from short-circuit execution suffices to discover optimal filter orderings vs. *(H2)* dependent short-circuit pipelines sit inside the endogenous blind zone (`J_min < J_cur ≤ J_max`), requiring **pre-mutation selective shadow execution** gated by the interval stopping rule `N * U_gap > c_probe_min + F_verif`.

- **Setup:** Instantiate two matched `BENCH34` workloads with identical passive telemetry `(s_A = 0.50, s_AB = 0.25)` under `A ;_sc B` (`J_cur = 1.50`):
  - **Env-Pos (`q = 1.0`):** $B$ rejects all $A$-rejected items (`J(B;A) = 1.25`, swap wins!).
  - **Env-Neg (`q = 0.0`):** $B$ accepts all $A$-rejected items (`J(B;A) = 1.75`, swap loses!).
  - Plus a **Stateful Variant (`NEON10-A2`)** where $A$ mutates an intermediate scratch slot on rejection.
- **Intervention (`SHADOW-EVCI`):** Compute `[J_min, J_max]` from passive telemetry alone; halt immediately with 0 probes whenever `J_cur ≤ J_min` or `N * U_gap ≤ c_probe_min + F_verif`; otherwise run `m` **pre-mutation shadow executions** of $B$ exclusively on $A$-rejected inputs (`X_A = 0`) and swap iff `q_hat > q*`.
- **Matched Controls:**
  1. `CTRL-PASSIVE-ONLY`: Reorders solely from passive telemetry (must fail to separate Env-Pos vs. Env-Neg!).
  2. `CTRL-RAND-PERTURB`: Uses randomized `B ;_sc A` order perturbations (tests `1 / (1 - s_A)` probe-waste law at `s_A = 0.90`!).
  3. `CTRL-POST-MUT-SHADOW`: Runs shadow $B$ on post-mutation state $\Sigma_A$ (tests `NEON10-A2` shadow bias!).
  4. `CTRL-SHORT-HORIZON`: Runs `SHADOW-EVCI` at `N = 30` (below stopping threshold `N * U_gap < c_probe + F_verif` — must abstain with 0 probes!).
- **Qualification Criteria:** `SHADOW-EVCI` achieves 100% correct swap/keep decisions on both Env-Pos and Env-Neg, uses `≈ (1 - s_A)` fewer probes than `CTRL-RAND-PERTURB` (`10×` at `s_A = 0.90`), avoids `CTRL-POST-MUT-SHADOW`'s bias, and achieves strictly positive net total value for `N > 160` while abstaining at `N = 30`.

---

## Experiment `EXP-NEON10-02` — Structural Subset DP Collapse & State-Dependent Cost Lifting (`NEON10-C1`)

**Target Platform:** `BENCH34` multi-constraint pipelines ($k \in \{4, 8, 12\}$ constraints).  
**Competing Hypotheses Separated:** *(H1)* Pure state-independent subset DP (`c_i` constant) suffices for general constraint pipelines vs. *(H2)* state-dependent evaluation costs flip the optimal order unless lifted to `c_i(S) = E[c_i | S passed]`, while sparse-component / low-rank structure collapses $O(k \cdot 2^k)$ DP to polynomial time.

- **Intervention:** Implement (a) component-decomposed + low-rank latent-class DP (`NEON10-C1`) and (b) lifted conditional-cost DP `c_i(S)`.
- **Matched Controls:** `CTRL-PURE-DP` (using marginal `E[c_i]`), `CTRL-MARGINAL-SMITH` (ignoring correlations), and `CTRL-FULL-2K-DP` (exact uncollapsed $2^k$ DP at $k = 12$).
- **Qualification Criteria:** On state-dependent cost workloads, lifted `c_i(S)` DP strictly beats `CTRL-PURE-DP` (which selects the inverted order); on sparse/low-rank $k = 12$ pipelines, collapsed DP matches `CTRL-FULL-2K-DP`'s execution cost within `0.1%` at `≥ 20×` lower synthesis wall-clock time.

---

## Experiment `EXP-NEON10-03` — Pure $v_t$ Second-Moment Pollution at $\beta_1 = 0$ & Split-Transaction Negative Learning (`NEON10-F1`, `NEON10-E1`)

**Target Platform:** **Agent L** + **GLM 5.4** (95,751-parameter persistent AdamW checkpoint).  
**Competing Hypotheses Separated:** *(H1)* Rolling back weights $\theta$ (or weights + momentum $m_t$) is sufficient for safe speculative developmental probing vs. *(H2)* failing to roll back **second moment $v_t$ alone** warps AdamW's diagonal metric and causes silent incumbent degradation even at $\beta_1 = 0$, whereas **Split-Transaction Rollback** (restoring all 8 components of $\Sigma_{\text{exec}}$ while committing an immutable failure certificate to $\mathcal{K}_{\text{dev}}$) eliminates corruption AND accelerates subsequent discovery.

- **Intervention (`SPLIT-TXN-FULL`):** On speculative probe abort, atomically restore `(\theta, m, v, t, sched, rng, data, buf)` via sparse touched-coordinate journaling while appending `(probe_sig, violation_reason)` into read-only-during-step memory $\mathcal{K}_{\text{dev}}$ (pruning future equivalent candidates!).
- **Matched Controls:**
  1. `CTRL-WEIGHT-ONLY`: Roll back $\theta$ only (leaves $m, v, t$ polluted).
  2. `CTRL-THETA-M-ONLY-BETA1-0`: Run GLM 5.4 with $\beta_1 = 0, \lambda = 0$ (or roll back $\theta$ and $m$, leaving **$v_t$ un-rolled-back**!) and execute an incumbent-orthogonal safe step immediately after an aborted high-gradient probe — directly testing `NEON10-F1`'s pure-$v_t$ metric-warping theorem!
  3. `CTRL-AMNESIAC-TXN`: Full 9-component physical rollback (discards failure certificate too — tests `NEON10-E1`'s negative-result pruning gain!).
- **Qualification Criteria:**
  1. `CTRL-THETA-M-ONLY-BETA1-0` exhibits statistically significant incumbent loss increase (`g_inc^T delta > 0`) vs. exact `0` drift in `SPLIT-TXN-FULL` across `≥ 5` seeds;
  2. `SPLIT-TXN-FULL` achieves bit-for-bit identical optimization trajectories on accepted steps while reducing subsequent candidate-probe count by `≥ 25%` vs. `CTRL-AMNESIAC-TXN` via failure-certificate pruning.

---

## Experiment `EXP-NEON10-04` — Hierarchical Selectively Indexed Operator Library vs. Flat Grammar Bloat & L5 Recursive Discovery (`NEON10-D1`, `E1`, `G1`)

**Target Platform:** `BENCH34` + GLM 5.4 multi-environment curriculum (`T = 10` fresh unfamiliar tasks).  
**Competing Hypotheses Separated:** *(H1)* Macro encapsulation (L4) expands expressivity and scales monotonically in a flat library vs. *(H2)* L4 only compresses search depth (and collapses under flat grammar bloat when $q < q_{\text{crit,flat}}$), whereas pairing **2-level hierarchical selective indexing** (`NEON10-E1`) with **L5 shadow-probing / fusion operators** (`NEON10-D1`) achieves genuine locked-verifier recursive investigative improvement (`NEON10-G1`).

- **Intervention (`I1-HIER-L5`):** Upgrade base investigative constructor $\mathcal{I}_0$ to $\mathcal{I}_1$ by adding (a) an L5 selective shadow-probe operator, (b) a 2-level signature-routed hierarchical operator + negative-certificate index, and (c) `q > q_crit_hier`-gated L4 macro admission/eviction.
- **Matched Controls:**
  1. `CTRL-I0-BASE`: Frozen base constructor $\mathcal{I}_0$.
  2. `CTRL-FLAT-L4`: Flat linear-scan operator library without hierarchical routing (must hit `q_crit_flat` bloat turnaround!).
  3. `CTRL-L0-MATCHED-BUDGET`: Identical total compute (charging `F_build(I1) + C_verif(I1)` + all probes + rollbacks + index ops) spent on ordinary Level-0 execution/training.
- **Qualification Criteria:** Over held-out unfamiliar tasks $\tau_1, \dots, \tau_{10}$ under immutable `V_lock` and `≥ 95%` incumbent retention, cumulative total cost of `I1-HIER-L5` (explicitly charging `F_build + C_verif`) strictly beats `CTRL-I0-BASE`, `CTRL-FLAT-L4`, and `CTRL-L0-MATCHED-BUDGET`.
