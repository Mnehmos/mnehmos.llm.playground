# CIE-NEON-08 — Experimental Specifications for GLM 5.4 & Constructed Neural Processor (Section 14)

**Status:** `[PROSPECTIVE — NOT EXECUTED]` — No neural training or CNP execution was performed by NEON in `CIE-NEON-08`. Each protocol below translates a principal mathematical discovery into a concrete, falsifiable experiment designed specifically to **distinguish competing mathematical explanations** on GLM 5.4 (95,751-parameter persistent conversational network) or the Constructed Neural Processor (12,333-parameter processor).

---

## Experiment `EXP-NEON08-01` — Autonomous Sequential LOAO Strategy Factorization (`NEON08-B3`, `NEON08-B1`)

**Target Platform:** GLM 5.4 (`Exp F` unfamiliar acquisition benchmark: `F3_three_entity_pref`, `F4_distractor_invariance`, plus new unseen `F5`).  
**Competing Explanations Distinguished:** *(H1)* Unfamiliar retention failure in GLM01 Exp F is inherent capacity saturation vs. *(H2)* it was caused by **bundle masking** (`S3 = Replay ⊗ PCGrad` fooling the ridge selector into unsafe `S2`) and is autonomously escapable via atomic strategy factorization.

- **Required Observations:** Per-probe 2D outcome vector `(new_task_val_loss L, sealed_incumbent_retention R_inc)` after micro-probes of `20` gradient steps, plus total wall-clock/FLOP counter.
- **Minimal Neural Construction:** No architectural change to the 95,751-param checkpoint; add a lightweight atomic strategy controller exposing $m = 4$ independent binary toggles: `a1 = IncumbentReplay`, `a2 = PCGrad`, `a3 = PreservingAdamW_TotalUpdateProj`, `a4 = AsymmetricNullspaceSlot`.
- **Proposed Developmental Intervention:** Run **Sequential Leave-One-Atom-Out (LOAO) Factorization** starting from the full safe bundle `{a1, a2, a3, a4}` (at most $m(m+1)/2 \le 10$ micro-probes of 20 steps each), pruning any single atom whose removal strictly decreases `L` while maintaining `R_inc ≥ 0.95`, then executing the autonomously constructed optimal subset `S*` for full acquisition.
- **Expected Causal Outcome:** Sequential LOAO autonomously drops drag atom `a2 (PCGrad)` (and retains `{a1, a3}` or `{a1, a3, a4}`), synthesizing a strategy outside `{S1, S2, S3}` that achieves **both** `R_inc ≥ 0.95` and faster acquisition than `S3`.
- **Matched Controls:**
  1. `CTRL-FIXED-BEST`: Fixed best strategy from `{S1, S2, S3}` (GLM01 baseline).
  2. `CTRL-ORACLE-A0`: Retrospective oracle selector restricted to `{S1, S2, S3}`.
  3. `CTRL-SIMULTANEOUS-LOAO`: 1-round simultaneous pruning (tests `NEON08-B3`'s masking counterexample).
- **Preservation Requirements:** Sealed incumbent accuracy `≥ 95.0%` across all prior GLM01 benchmarks (`unseen-ID`, `induction`, `composition`).
- **Resource Accounting:** Charge ALL `≤ 10 × 20 = 200` micro-probe steps + full training steps + verification evals into total FLOP budget; controls receive identical total step budget.
- **Qualification Criteria:** Autonomous `S*` achieves `R_inc ≥ 0.95` AND strictly lower `L_new` than `CTRL-ORACLE-A0` at matched total steps, breaking the fixed-repertoire oracle ceiling (`NEON08-B1`).
- **Failure Interpretation:** If ALL subsets fail `R_inc ≥ 0.95`, the obstruction is **not** bundle masking — proceed immediately to `EXP-NEON08-03` (`NEON08-D2/D3` capacity/context diagnosis).

---

## Experiment `EXP-NEON08-02` — Decision-Specific Active Splitting & EVDSI Stopping (`NEON08-A1`, `NEON08-A2`, `NEON08-C1`)

**Target Platform:** Constructed Neural Processor (CNP / BENCH32-style constraint-geometry benchmark).  
**Competing Explanations Distinguished:** *(H1)* Exhaustive structural identification (126,430 transformation pairs) is necessary for constraint-aware routing vs. *(H2)* decision-sufficient boundary probing + global EVDSI stopping recovers $>95\%$ of selection savings at $<1\%$ diagnostic cost, while **semantic relabeling canonicalization** breaks the 4.08% ceiling.

- **Required Observations:** Candidate strategy costs `J(a, h)`, posterior belief `mu` over hypothesis cluster, Bayesian regret diameter `Delta_reg(mu)`, probe cost `c_q`, and relabeling execution costs under `Aut_sem`.
- **Minimal Neural Construction:** Freeze the 12,333-param processor; replace the exhaustive 126,430-pair extractor with (a) a greedy decision-partition splitter selecting probes `q` maximizing 1-step or 2-step `EVDSI(q; mu)`, (b) hard stopping gate `if Delta_reg(mu) <= c_min: act immediately`, and (c) an operational canonicalizer choosing `phi* = argmin_{phi in sample(Aut_sem)} J(a*, phi(r))`.
- **Proposed Developmental Intervention:** Run progressive probing with EVDSI stopping, then apply canonical representation relabeling `phi*` before execution.
- **Expected Causal Outcome:** (1) Decision-specific probing cuts diagnostic evaluations by `≥ 100×` (from `126,430` to `< 1,000` pairs) while retaining `≥ 95%` of BENCH32's `2.83–4.08%` selection gain, flipping **net** economic value from negative to positive. (2) Operational canonicalization within `Aut_sem` delivers total cost savings **strictly exceeding** the `4.08%` fixed-representation oracle ceiling!
- **Matched Controls:**
  1. `CTRL-EXHAUSTIVE`: Full 126,430-pair BENCH32 diagnostic baseline.
  2. `CTRL-MYOPIC-STOP`: Stop when `max_q EVDSI_1step(q) ≤ 0` (tests `NEON08-A2`'s 2-probe XOR under-investigation theorem).
  3. `CTRL-HIGH-DISTORT-RELABEL`: Deliberately apply margin-violating relabelings (`eta_0 + eta_1 > margin`) to test `NEON08-C1`'s winner-flip prediction.
- **Preservation Requirements:** Exact semantic equivalence verified on 100% of canonicalized instances (`Sem(phi*(r)) == Sem(r)`).
- **Resource Accounting:** Total wall-clock + FLOPs = probe extraction + belief update + canonicalization search + execution cost.
- **Qualification Criteria:** Net total cost strictly below both `CTRL-EXHAUSTIVE` and fixed-representation oracle; margin-violating relabelings induce `> 0` strategy flips (falsifying universal winner invariance).
- **Failure Interpretation:** If decision-specific probing fails to compress pairs by `≥ 10×`, the decision boundary is parity-tangled in the current probe basis (`NEON08-A1` counterexample), triggering Investigation B probe construction.

---

## Experiment `EXP-NEON08-03` — Directed Transport-Orthogonality Repair of `E3` (`NEON08-E1`, `NEON08-E2`)

**Target Platform:** GLM 5.4 (`Exp E` geometry benchmark).  
**Competing Explanations Distinguished:** *(H1)* Geometric constraints inherently hurt neural learning vs. *(H2)* GLM01 `E3` (`0.073`) and `E5` (`0.027`) failed **specifically** because hard block-diagonal masks severed cross-phase transport bandwidth (`P_s W P_r = 0`), whereas directed transport-orthogonal masks recover full competence while maintaining near-zero static overlap.

- **Required Observations:** Static subspace overlap `||U_s^T U_r||_F`, directed cross-phase transport effective rank `rank_tau(P_s W P_r)`, trace Gramian score `J_geom(U)` at step 200, val/sealed accuracy, convergence step.
- **Minimal Neural Construction:** Identical 95,751-param architecture and exact `E3` orthogonal mode storage subspaces `U_r, U_s` (`P_s P_r = 0`), modifying ONLY the weight mask to **unblock the directed off-diagonal transport block** `P_s W P_r` (keeping `P_r W P_s = 0` and static storage orthogonal).
- **Proposed Developmental Intervention:** Train `E3-DirectedTransport` under identical hyperparameters to GLM01 `E3`, and simultaneously evaluate `J_geom(U)` (`NEON08-E2`) at step 200 across `{E3, E3-Directed, E4-SVD, E6-Soft}`.
- **Expected Causal Outcome:** Unblocking only `P_s W P_r` lifts `E3` sealed accuracy from `~0.073` to `≥ 0.200` (matching/exceeding `E6`), while keeping static storage overlap `< 0.02`; step-200 `J_geom(U)` correctly ranks final sealed performance across all 4 variants.
- **Matched Controls:**
  1. `CTRL-E3-HARD`: Original GLM01 hard block-diagonal mask (`P_s W P_r = 0`).
  2. `CTRL-E4-SVD`: Empirical trace-SVD transfer (`chk02b` basis).
  3. `CTRL-E6-SOFT`: Soft orthogonality regularization (`0.30`).
  4. `CTRL-E4-OOD`: Evaluate `E4-SVD` vs `E6-Soft` on an OOD task whose transport subspace is orthogonal to `chk02b` (tests `NEON08-E2` counterexample where `E6` beats stale `E4`).
- **Preservation Requirements:** Prior mode competence preserved at `≥ 95%` when cross-mode transport is directed (`r → s` open, `s → r` blocked).
- **Resource Accounting:** Track exact mask overhead, step-200 SVD extraction cost (`O(n d^2)`), and steps-to-emergence.
- **Qualification Criteria:** `E3-DirectedTransport ≥ 0.200` sealed accuracy (≥ 2.5× lift over `CTRL-E3-HARD`) with overlap `< 0.02`; `J_geom` Spearman rank correlation `≥ 0.8` with final sealed scores.
- **Failure Interpretation:** If `E3-DirectedTransport` remains `< 0.12`, then static subspace misalignment with input/output readouts (not merely inter-phase transport) is the primary bottleneck, pointing to `NEON08-D2` basis alignment.

---

## Experiment `EXP-NEON08-04` — Obstruction Diagnosis, Rank Consolidation & Context Lifting (`NEON08-D1`, `NEON08-D2`, `NEON08-D3`, `NEON08-F1`)

**Target Platform:** GLM 5.4 (stalled unfamiliar acquisition / `F3` & `D-Reuse-2` length generalization).  
**Competing Explanations Distinguished:** *(H1)* Stagnation is an optimizer bug solvable by invertible reparameterization vs. *(H2)* stagnation decomposes sharply into O1/O2/O6 (solvable by rank consolidation + asymmetric nullspace reclamation) vs. O5 span conflict (requiring Agent L context lifting).

- **Required Observations:** Scale-invariant alignment ratio `gamma_pp^2` (`NEON08-F1`), readout span projection residual `||x_new - P_{X_inc} x_new||` (`NEON08-D3`), directional curvature HVP `v^T H_inc v` (O2), and `r_safe / (eps_mach ||theta||)` (O4).
- **Minimal Neural Construction:** Add an explicit SVD rank-consolidation routine on MLP/readout channels (merging redundant rank `r < k` into `r` channels, initializing `k - r` freed channels asymmetrically `u_free ≠ 0, v_free = 0` gated by an explicit context-mode indicator `c` from Agent L).
- **Proposed Developmental Intervention:** Run the 4-metric diagnostic at step 0 of unfamiliar task `F3`:
  - If span residual `> 0` and `r < k`: execute `Consolidate + AsymmetricNullspace` (`NEON08-D2`) followed by `PreservingAdamW` (`NEON08-B2` non-commutative pipeline `sigma2 ∘ sigma1`).
  - If span residual `≈ 0` with conflicting target (`NEON08-D3`): inject context-lifting feature `c_new` before acquisition.
- **Expected Causal Outcome:** Non-commutative `sigma2 ∘ sigma1` achieves `≥ 95%` retention AND `≥ 90%` new-task accuracy on `F3` where neither `sigma1` alone, `sigma2` alone, nor reverse `sigma1 ∘ sigma2` succeeds; `gamma_pp^2` at step 10 predicts final safe gain better than initial training loss across widths/seeds (`NEON08-F1`).
- **Matched Controls:**
  1. `CTRL-RAND-ORTH`: Invertible random orthogonal reparameterization `Q` (tests `NEON08-D2` Part 1 invariance: must NOT solve O1/O2).
  2. `CTRL-REVERSE-ORDER`: `sigma1 ∘ sigma2` (tests `NEON08-B2` non-commutativity).
  3. `CTRL-NO-CONTEXT-LIFT`: Same optimizer without context bit on span-conflicting task (tests `NEON08-D3` impossibility).
- **Preservation Requirements:** Exact zero-order incumbent output drift `≤ 1e-5` immediately post-consolidation; `≥ 95%` sealed incumbent retention post-training.
- **Resource Accounting:** Include SVD consolidation FLOPs + HVP diagnostic FLOPs + context-gate parameters in total budget.
- **Qualification Criteria:** `sigma2 ∘ sigma1` passes `≥ 95%` retention and strictly beats `CTRL-RAND-ORTH` and `CTRL-REVERSE-ORDER`; span-conflicting control stalls near theoretical projection floor `||P_{X_inc} e_new||^2` while context-lifted model escapes.
- **Failure Interpretation:** If consolidation fails to unlock capacity despite `r < k`, context gate leakage `|c_inc| > 0` is violating pathway isolation (measure `c_inc` directly).

---

## Experiment `EXP-NEON08-05` — Two-Cycle Locked-Verifier Recursive Developmental Improvement (`NEON08-B4`, `NEON08-G1`, `NEON08-H1`)

**Target Platform:** GLM 5.4 persistent multi-task curriculum (`T_1 → T_2 → T_heldout`).  
**Competing Explanations Distinguished:** *(H1)* Observed multi-task speedups are merely Level-0 weight transfer vs. *(H2)* genuine **Verified Recursive Developmental Improvement (VRDI)** at Levels 2–4 under matched total compute and an immutable locked verifier `V_lock`.

- **Required Observations:** Locked-verifier efficiency `eta_dev` (held-out unfamiliar tasks solved per 1,000 total FLOPs at `≥ 95%` retention), complementarity `Gamma(K, dK)` (`NEON08-G1`), and cumulative investigative/construction/verification cost ledger.
- **Minimal Neural Construction:** Separate strictly immutable external evaluator `V_lock` (read-only held-out tasks + sealed incumbents) from the developmental controller implementing Cycle 1 (LOAO factorization `EXP-01`) and Cycle 2 (trace-SVD geometry extraction + symmetry-quotient template constructor `K` + EVDSI stopping).
- **Proposed Developmental Intervention:** Execute 2 consecutive autonomous meta-cycles on curriculum `T_1, T_2`, then freeze mechanisms and evaluate acquisition efficiency on completely unseen future task family `T_heldout` under strict total-compute parity.
- **Expected Causal Outcome:** Strictly monotonic locked-verifier efficiency `eta_dev(Cycle 2) > eta_dev(Cycle 1) > eta_dev(Cycle 0)`, strictly exceeding the matched-FLOP Level-0 control on `T_heldout`, with positive complementarity `Gamma > 0` (e.g., acquiring a canonical 2-digit place-value representation multiplies accuracy of prior arithmetic primitives on `D-Reuse-2`).
- **Matched Controls:**
  1. `CTRL-L0-MATCHED-FLOP`: Identical total FLOP budget (including Cycle 1 & 2 search/factoring/SVD/verification FLOPs!) spent purely on Level-0 weight training with frozen baseline acquisition mechanism.
  2. `CTRL-OOD-META-TRANSFER`: Deploy Cycle 2's symmetry constructor `K` on a symmetry-breaking task family to test `NEON08-B4`/`H1-F4` negative meta-transfer bound (`p_miss ≥ 1 - 1/M`).
- **Preservation Requirements:** Immutable `V_lock` enforces `≥ 95%` retention across all prior tasks at every cycle; any candidate mechanism failing `V_lock` is rolled back and its wasted compute remains charged to the ledger!
- **Resource Accounting:** **Zero-hidden-cost ledger**: every probe, ablation, SVD, rollback, and verification forward pass is summed into `R_tot`.
- **Qualification Criteria:** `eta_dev(Cycle 2) > eta_dev(Cycle 1) > eta_dev(CTRL-L0-MATCHED-FLOP)` on `T_heldout` with `R_inc ≥ 0.95` across `≥ 3` seeds.
- **Failure Interpretation:** If `Cycle 2 ≤ CTRL-L0-MATCHED-FLOP`, inspect the exact cost ledger to identify which `NEON08-H1` failure mode fired (`F1` ceiling, `F4` meta-transfer miss, or `F5` investigative overhead exceeding constructive surplus).
