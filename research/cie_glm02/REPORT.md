# CIE-GLM02 — Formally Guided Neural Development

**Assigned Researcher:** GLM 5.4  
**Research Program:** Computational Inductive Engineering (CIE) — Integrating `CIE_NEON_GLM01.lean` & `CIE_NEON_GLM01_FiniteStep.lean`  
**Parent Persistent Checkpoint:** `research/cie_glm01/checkpoints/chk02b_canonical_ccsr.pt` (`78,083` stored FP32 parameters, SHA-256 `97feca9bc813e1f5...`, preserved byte-identical alongside all 7 historical `CIE-GLM01` checkpoints)  
**Branch:** `research/cie-glm02`  
**Environment:** Local CPU-only laptop workspace (12-core AMD64, 16.4 GB RAM, Python 3.13.1, PyTorch 2.15.0+cpu)

---

## 1. Executive Summary

We translated all 8 prioritized kernel-checked theorems from NEON's Lean 4 formalizations (`CIE_NEON_GLM01.lean` and `CIE_NEON_GLM01_FiniteStep.lean`) into executable PyTorch developmental operators in [glm02_core/neon_mechanics.py](glm02_core/neon_mechanics.py) and ran four matched causal experiments from our canonical `CIE-GLM01` conversational checkpoint (`chk02b_canonical_ccsr.pt`, 78,083 params) while preserving all 7 historical parent checkpoints byte-identical (`verify_all_glm02.py` = `PASS`). Every Experiment 1 and Experiment 4 preservation check enforces the Codex Verification Checkpoint 4 audit obligations: pre-step incumbent gradients paired against realized executed parameter deltas, explicit pre-projection momentum leakage and executed slack checks, locked-panel paired-UID retention at the `0.95` threshold, reproducible RNG rollback with renewed restoring-step verification, and matched-contrast attribution starting from the same experienced checkpoint.

### Principal Empirical Outcomes

1. **Experiment 1 — Optimizer-aware preservation beats first-order gradient surgery, and finite-step curvature requires behavioral verification:** Starting from `chk02b_canonical_ccsr.pt` and its live AdamW optimizer state on high-conflict unfamiliar task `F3_three_entity_pref` (120 proposed steps, zero replay):
   - Conventional AdamW (`Arm1`) suffered `+1.737` incumbent loss increase and collapsed to **`0.400`** sealed paired retention (`58/145`).
   - Euclidean PCGrad (`Arm2`) suffered **`27` live CE 2.2 metric violations** (`<g_old, -M^{-1} g_proj> > 0`), `+9.606` cumulative second-order curvature residual, and `0.531` paired retention.
   - Metric-PCGrad (`Arm3`, Theorem 2.2(2)) cut metric violations to `3`, yet momentum leakage (Theorem 2.2(3)) and standard decoupled weight decay (Theorem P1) drove `1stOrd = +3.089` and `0.345` paired retention.
   - Complete displacement projection + anchor-centered decay (`Arm4`, Theorems P2a & P1) achieved **zero metric/slack violations** and `1stOrd = -2.195`, yet unguarded finite-step curvature (`R2Curv = +2.524`) still escaped to `dL_inc = +0.329` and `0.772` paired retention.
   - Complete displacement projection + deadband curvature barrier + locked paired-UID `>= 0.95` behavioral verification & verified rollback (`Arm5`, `glm02_chk01_exp1_verified_preserv.pt`) suppressed curvature escape (`R2Curv = +0.213`), reduced incumbent loss (`dL_inc = -0.062`), and achieved **`0.959` (`139/145`) sealed paired retention** (`0.982` locked-dev paired retention) alongside **`0.750` new-task sealed accuracy** (`0.840` val) with `116` accepted and `4` rejected updates.
2. **Experiment 2 — Exact mechanistic localization of accessibility & GEVP causal dissociation:** Counterfactual tracing (`linear_pathway_accessibility_exact`, `simultaneous_pairwise_utilization_iff`) localized `chk01` (`0.000` exact) and `chk02` (`0.080` exact) failures to output-consumer nullspaces (`94` and `132` of 150 items), whereas `chk02b` achieved **`1.000` simultaneous pairwise utilization** (`Delta_mu = +19.86`, `b_base = -10.11`) with only `5/150` errors (all `C4_nuisance_competition`). Counterfactual patching produced a stark double dissociation: patching only the recurrent workspace `(K, V, u)` flipped **`97.3%` (`146/150`)** of answers (`78.0%` on adversarial paraphrases), while patching `h_core` flipped **`0.0%`**. NEON's Generalized Eigen-Subspace Recovery (`generalized_eigen_subspace_recovery`) decomposed `h_core` into `44` pure-prefix ($\lambda < 0.2$), `25` mixed, and `11` pure-value ($\lambda > 0.8$) axes; causally ablating 16 pure-value axes caused a **`13×` larger free-running value drop** (`-0.0867` to `0.880`) than ablating 16 pure-prefix axes (`-0.0067` to `0.960`).
3. **Experiment 3 — Theorem 7.3 asymmetric reactivation verified to machine precision, while Theorem 7.2's L1 bound inverted channel redundancy on dense weights:** Reclaiming channels with doubly-zeroed weights (`u=0, v=0`) produced exact zero step-0 perturbation and total gradient deadlock (`grad_u0 = 0.0000`, `grad_v0 = 0.0000`, `new_sealed = 0.000`). Asymmetric zero-perturbation reactivation (`u=0, v!=0`) achieved **`0.00e+00` step-0 logit perturbation**, **`0.00e+00` incumbent `v`-gradient**, strictly nonzero **`grad_u0 = 2.3780`**, and `0.750`–`0.767` new-task sealed accuracy (vs. `10.5` step-0 logit blast for random re-init). Crucially, Theorem 7.2's L1 bound (`5.83–13.00`) misranked redundant channels in dense `chk02b` (pruning the 16 lowest-L1 channels destroyed retention to `0.152`). Running an exact 72-channel Leave-One-Out (LOO) audit (`Exp 3b`) revealed `50/72` channels with individual `dL <= 0.01` — including 3 of the 5 *highest* L1-bound channels (`(3,10)`, `(3,12)`, `(1,1)`). Reclaiming the 2 jointly safest LOO channels (`518` params = `0.66%` of model) with protected asymmetric reactivation (`glm02_chk02_exp3_asymmetric_reclaimed.pt`) achieved **`0.0e+00` step-0 perturbation, `0.986` (`143/145`) final paired retention, improved `L_inc = 0.103`**, and `0.467` new sealed vs `0.400` for doubly-zeroed deadlock.
4. **Experiment 4 — Honest EDO outcome: `NEON_EDO_SELECTOR` beat every active fixed strategy (+0.091 to +1.212 in `J`, 37% lower cost) yet lost to fixed `ABSTAIN` (`+0.5260` vs `+0.6120`, delta `-0.0860`):** Under a strictly matched `80.0`-unit lifecycle budget across 5 prospective unfamiliar tasks × 2 seeds (10 runs per policy, charging the `6.0`-unit upfront NEON diagnostic suite), `NEON_EDO_SELECTOR` correctly abstained on already-mastered tasks (`P1`, `P4`: `6.0` units, `1.000` retention) and activated `PROTECT` on high-conflict `P2` (`0.733` new sealed, beating `ABSTAIN` `+0.4285` vs `+0.4000`). However, it failed to abstain on `P5_contradictory_trap` because **even value-only cross-entropy gradient polarization on random contradictory labels was `+0.2103` (not `0`)**, driven by the shared confidence-suppression gradient on a converged incumbent, and it exposed a **dev-to-sealed retention guard transfer gap** (`0.95` on `inc_val` yielded `0.927`–`0.955` on `sealed_std`).

---

## 2. Experiment 1 — Optimizer-Aware Computational Preservation (Audit-Hardened)

**Source:** [run_exp1_preservation.py](run_exp1_preservation.py) · **Results:** [results/exp1_preservation_results.json](results/exp1_preservation_results.json) · **Checkpoint:** `checkpoints/glm02_chk01_exp1_verified_preserv.pt` (`SHA-256: b34675856c185bb6...`, 78,083 params)

All 5 arms start from identical `chk02b_canonical_ccsr.pt` weights + saved live AdamW state (`lr=2e-3`, `wd=1e-2`), see the exact same 120-step minibatch stream of `F3_three_entity_pref` with **zero replay**, and measure pre-step incumbent gradients `g_old_locked_pre` against realized post-rounding parameter deltas `delta_realized = theta_after - theta_before` on the locked 125-item `inc_val` panel.

| Arm | `dL_inc` | Logit RMS | `IncStd` Exact | Paired `Ret` (`145` base) | `NewSld` (`F3`) | Sum `1stOrd` (Pre-Step) | Sum `R2Curv` (Finite-Step) | CE 2.2 Viol. | Pre-Proj `|MomLeak|` | Acc / Rej |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Arm1_conventional_adamw` | `+1.737` | `1.272` | `0.387` | `0.400` (`58/145`) | `0.767` | `+2.031` | `-0.294` | `0` (n/a) | `0.159` | `120 / 0` |
| `Arm2_euclidean_pcgrad` | `+0.594` | `1.017` | `0.513` | `0.531` (`77/145`) | `0.700` | `-9.012` | `+9.606` | **`27`** | `0.097` | `120 / 0` |
| `Arm3_metric_pcgrad` | `+1.426` | `1.178` | `0.333` | `0.345` (`50/145`) | `0.733` | `+3.089` | `-1.663` | `3` | `0.107` | `120 / 0` |
| `Arm4_total_disp_proj` | `+0.329` | `0.931` | `0.747` | `0.772` (`112/145`) | **`0.783`** | `-2.195` | `+2.524` | **`0`** | `0.056` | `120 / 0` |
| **`Arm5_total_disp_verified`** | **`-0.062`** | **`0.564`** | **`0.927`** | **`0.959`** (`139/145`) | `0.750` | `-0.182` | **`+0.213`** | **`0`** | `0.008` | `116 / 4` |

### First-Order Predictions vs. Finite-Step Outcomes

1. **Exact confirmation of CE 2.2 & Theorem 2.2(3):** `Arm2` had `27/120` steps where Euclidean-orthogonal gradients violated `<g_old, -M^{-1} g_proj> <= 0`. `Arm3` enforced Metric-PCGrad, yet unprojected AdamW momentum leakage (`mean |MomLeak| = 0.107`) + standard weight decay still produced net positive first-order harm (`+3.089`) and `0.345` retention.
2. **Exact confirmation of CE P3 (Exact-Tangent Curvature Escape):** `Arm4` enforced Theorem P2a (`0` slack violations) and Theorem P1 anchor-centered decay, yielding strongly negative first-order prediction (`-2.195`) — **yet positive second-order curvature (`R2Curv = +2.524`) overran the tangent guarantee**, raising `L_inc` by `+0.329` and dropping retention to `0.772`.
3. **Why `Arm5` qualified (`0.959` sealed paired retention, `0.982` locked-dev paired retention):** Adding the deadband curvature slack, trust-region step scaling on rejection, and locked 125-item paired-UID `>= 0.95` verification with reproducible RNG rollback (`116` accepted, `4` rejected, `19` verification passes, `244` total grad evals) reduced `R2Curv` by **`12×`** (`+2.524 → +0.213`) and achieved `dL_inc = -0.062` while still acquiring `0.750` sealed accuracy on `F3_three_entity_pref`.

---

## 3. Experiment 2 — Computational Accessibility & GEVP Subspace Dissociation

**Source:** [run_exp2_accessibility.py](run_exp2_accessibility.py) · **Results:** [results/exp2_accessibility_results.json](results/exp2_accessibility_results.json)

### 3.1 Five-Cause Counterfactual Accessibility Taxonomy (150 Sealed Pairs Each)

| Checkpoint & Split | Exact | Pairwise Util (`b<0 ∧ -b<Δμ`) | `Δμ` (Contrast Shift) | `b_base` | Workspace Patch Flip | `h_core` Patch Flip | Failure Causes (`C1`–`C5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `chk01` (`sealed_std`) | `0.000` | `0.053` | `+0.25` | `-0.06` | `0.000` | `0.000` | `C3_nullspace: 94`, `C4_nuisance: 55`, `C1_missing: 1` |
| `chk02` (`sealed_std`) | `0.080` | `0.413` | `+4.16` | `-1.85` | `0.080` | `0.000` | `C3_nullspace: 132`, `C4_nuisance: 6` |
| **`chk02b` (`sealed_std`)** | **`0.967`** | **`1.000`** | **`+19.86`** | **`-10.11`** | **`0.973`** | **`0.000`** | **`C4_nuisance: 5`** |
| `chk02b` (`sealed_adv`) | `0.693` | `0.827` | `+15.30` | `-7.53` | `0.780` | `0.000` | `C4_nuisance: 19`, `C5_routing/slot: 9`, `C5_prefix: 9`, `C3_nullspace: 8`, `C1_missing: 1` |

- **Causal mechanism established:** On `chk02b`, patching ONLY the associative workspace `(K, V, u)` at the value step flips **`97.3%`** of unseen-identifier predictions to the counterfactual value, whereas patching `h_core` flips **`0.0%`**. This directly confirms that `chk02b` routes entity-bound content cleanly through the norm-aligned workspace channel rather than leaking through `h_core`. On adversarial paraphrases (`sealed_adv`), the `46` failures decompose cleanly into nuisance competition (`19`), routing/prefix syntax errors (`18`), output nullspaces (`8`), and missing encoding (`1`).

### 3.2 Generalized Eigen-Subspace Recovery (`generalized_eigen_subspace_recovery`) + Causal Ablation on `chk02b`

Solving $\Sigma_V q_j = \lambda_j (\Sigma_P + \Sigma_V + 10^{-5} I) q_j$ over `chk02b`'s 80-dimensional `h_core` yielded `44` pure-prefix axes ($\lambda < 0.2$), `25` mixed axes ($0.2 \le \lambda \le 0.8$), and `11` pure-value axes ($\lambda > 0.8$; range `[0.0000, 0.9994]`, median `0.1300`). Orthogonally projecting out 16 axes during free-running generation:

| Intervention (`k = 16` of 80 `h_core` axes ablated) | Free-Running Exact | Prefix Acc | Value Acc | Value Drop vs Baseline |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (`chk02b`, unablated) | `0.9667` | `1.0000` | `0.9667` | `0.0000` |
| Ablate 16 pure-prefix axes ($\lambda \to 0$) | `0.9600` | `1.0000` | `0.9600` | `-0.0067` |
| Ablate 16 mixed axes ($0.2 \le \lambda \le 0.8$) | `0.9267` | `1.0000` | `0.9267` | `-0.0400` |
| **Ablate 16 pure-value axes ($\lambda \to 1$)** | **`0.8800`** | `1.0000` | **`0.8800`** | **`-0.0867` (`13×` pure-prefix drop)** |

---

## 4. Experiment 3 — Renewable Developmental Capacity (Theorems 7.2, 7.3, P5b)

**Sources:** [run_exp3_renewable_capacity.py](run_exp3_renewable_capacity.py), [run_exp3b_exact_reclaim.py](run_exp3b_exact_reclaim.py) · **Results:** [results/exp3_renewable_capacity_results.json](results/exp3_renewable_capacity_results.json) · **Checkpoint:** `checkpoints/glm02_chk02_exp3_asymmetric_reclaimed.pt` (`SHA-256: 207a178b88f1ca77...`, 78,083 params)

### 4.1 Phase 3a: L1-Bound Selection (`16/72` Channels = `4,144` Params = `5.31%` of Model, 80 Audit Passes)

| Arm (Slot-Only Training, 120 Steps) | Step-0 Max Logit Pert. vs Pruned | Step-0 `‖grad_u‖` (New) | Step-0 `‖grad_v‖` (New) | Step-0 `‖grad_v‖` (Old) | Post `NewSld` | Post Paired `Ret` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E3_doubly_zeroed_slot_only` (`u=0, v=0`) | **`0.00e+00`** | **`0.0000`** | **`0.0000`** | `0.00e+00` | **`0.000`** (deadlock!) | `0.152` |
| `E3_asymmetric_slot_only` (`u=0, v≠0, lr=8e-3`) | **`0.00e+00`** | **`2.3780`** | `0.0000` | **`0.00e+00`** | **`0.750`** | `0.407` |
| `E3_asymmetric_slot_only_hiLR` (`lr=1.5e-2`) | **`0.00e+00`** | **`2.3780`** | `0.0000` | **`0.00e+00`** | **`0.767`** | `0.241` |
| `E3_random_both_slot_only` (`u≠0, v≠0`) | **`1.05e+01`** (broken!) | `3.4911` | `2.2095` | `1.61e+00` | `0.750` | `0.200` |

### 4.2 Phase 3b: Exact 72-Channel Leave-One-Out Sensitivity Audit (`75` Audit Passes Charged) + Protected Reclamation

Because Theorem 7.2's worst-case L1 bound was loose (`5.83–13.00`), pruning 16 L1-ranked channels immediately damaged the incumbent (`pruned_ret = 0.152`). Auditing all 72 channels empirically via Leave-One-Out (`Exp 3b`) revealed that **`50/72` channels individually changed `L_inc` by `<= 0.01`**, and 3 of the 5 *largest* L1-bound channels (`(3,10)`, `(3,12)`, `(1,1)`) were actually among the *most redundant* (`dL = -0.0087` to `-0.0028`!). Greedily selecting the jointly safe subset (`[(3,10), (3,0)]`, `518` reclaimed params = `0.66%` of model) and training ONLY those 2 slots with total-displacement protection:

| Arm (Exp 3b, 2 Jointly Safe LOO Channels, 100 Protected Steps) | Step-0 Pert. vs Pruned | Step-0 Paired `Ret` | Step-0 `‖g_new‖` | Post `NewSld` | Post Paired `Ret` | Final `L_inc` (vs `0.132` parent) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E3b_loo_doubly_zeroed_protected` | `0.0e+00` | `0.993` | **`0.0000`** | `0.400` (zero-shot) | `0.993` | `0.121` |
| **`E3b_loo_asymmetric_protected` (`glm02_chk02`)** | **`0.0e+00`** | **`0.993`** | **`0.1584`** | **`0.467`** | **`0.986`** (`143/145`) | **`0.103`** |

---

## 5. Experiment 4 — Predictive Developmental Supervision & Economic Observability

**Source:** [run_exp4_predictive_supervision.py](run_exp4_predictive_supervision.py) · **Results:** [results/exp4_predictive_supervision_results.json](results/exp4_predictive_supervision_results.json)

Matched-contrast causal attribution from the same experienced checkpoint `chk02b_canonical_ccsr.pt`, across 5 prospective unfamiliar tasks × 2 seeds (`401, 402`), under a **strictly matched `80.0`-unit lifecycle budget** (charging the `6.0`-unit NEON diagnostic suite to `NEON_EDO_SELECTOR`). Net utility: $J(a) = V_{\mathrm{acq}} - 2(1 - \mathrm{Ret}_{\mathrm{paired}}) - 0.002 \cdot C_{\mathrm{life}}$, with paired sealed retention $\ge 0.95$ reported separately.

### 5.1 Aggregate Leaderboard (10 Runs per Policy, Matched 80-Unit Budget)

| Policy | Mean `NewSld` | Mean Paired `Ret` | `Qual >= 95%` Rate | Mean Lifecycle Units | Mean EDO Utility `J` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CONTINUE` (conventional AdamW) | `0.636` | `0.419` | `0.10` | `80.0` | `-0.6857` |
| `RECLAIM` (2 LOO asymmetric slots) | `0.612` | `0.981` | `1.00` | `80.0` | `+0.4134` |
| `PROTECT` (Arm 5 verified total-disp) | **`0.700`** | `0.948` | `0.50` | `80.0` | `+0.4348` |
| `REORGANIZE` (anchor Lyapunov trap) | `0.612` | `0.992` | `1.00` | `80.0` | `+0.4354` |
| **`NEON_EDO_SELECTOR` (5-action)** | **`0.692`** | **`0.968`** | `0.60` | **`50.4`** (`-37%` cost) | **`+0.5260`** |
| **`ABSTAIN` (best fixed overall)** | `0.612` | **`1.000`** | **`1.00`** | **`0.0`** | **`+0.6120`** |

### 5.2 Per-Task Breakdown & Honest Failure Diagnosis

| Prospective Task | `zs_val` | `TotalCoh` | `ValueCoh` | Selector Action | Selector `NewSld / Ret / Units / J` | Best Fixed `ABSTAIN` (`New / J`) | Best Active Fixed (`New / J`) |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| `P1_compatible_distractor` | `0.950` | `+0.326` | `+0.325` | **`ABSTAIN`** | `1.000 / 1.000 / 6.0 / +0.9880` | `1.000 / +1.0000` | `REORG: 1.000 / +0.8400` |
| `P2_high_conflict_3entity` | `0.325` | `+0.912` | `+0.912` | **`PROTECT`** | **`0.733 / 0.927 / 80.0 / +0.4285`** | `0.400 / +0.4000` | `PROT: 0.758 / +0.4397` |
| `P3_gift_transfer` | `0.500` | `+0.861` | `+0.861` | `PROTECT` | `0.575 / 0.955 / 80.0 / +0.3254` | `0.600 / +0.6000` | `REORG: 0.600 / +0.4400` |
| `P4_double_correction` | `1.000` | `+0.600` | `+0.566` | **`ABSTAIN`** | `1.000 / 1.000 / 6.0 / +0.9880` | `1.000 / +1.0000` | `RECL: 1.000 / +0.8262` |
| `P5_contradictory_trap` | `0.250` | `+0.204` | **`+0.210`** | `PROTECT` (miss!) | `0.150 / 0.955 / 80.0 / -0.0997` | **`0.060 / +0.0600`** | `REORG: 0.060 / -0.1000` |

**Three mechanistic lessons from Experiment 4's honest loss to `ABSTAIN` (`-0.0860` in `J`):**
1. **Cross-Entropy Coherence Inflation on Confident Incumbents (`P5_contradictory_trap`):** Even after isolating *only* the answer-value loss gradient (`ValueCoh`), random contradictory labels produced `+0.2103` coherence (above the `0.08` abstention cutoff) because every minibatch shared the same confidence-suppression gradient direction against the confident incumbent prediction!
2. **Training-Gain vs. Sealed-Generalization Gap (`P3_gift_transfer`):** Local trust-region predicted training gain (`+0.081`) and high training coherence (`+0.861`) did not guarantee OOD generalization on novel `"gave her X to me"` syntax (`0.575` vs `0.600` zero-shot).
3. **Dev-to-Sealed Retention Guard Margin (`P2`):** Enforcing `>= 0.95` paired retention on `inc_val` (125 items) allowed sealed `inc_sealed_std` paired retention to dip to `0.921–0.927` on `P2`, showing that finite-sample guard transfer requires a stricter dev floor (e.g., `0.97–0.98` or a binomial confidence buffer).

---

## 6. Independent Verification & Checkpoint Registry (`verify_all_glm02.py` = `PASS`)

| Checkpoint | Params | Bytes | SHA-256 | Replayed Sealed Metrics |
| :--- | ---: | ---: | :--- | :--- |
| `glm02_chk01_exp1_verified_preserv.pt` | `78,083` | `996,371` | `b34675856c185bb685d7908f232613a860f8f793f4b321b55264c7d6e6215c13` | `inc_std = 0.927` (`0.959` ret), `F3_new = 0.750` |
| `glm02_chk02_exp3_asymmetric_reclaimed.pt` | `78,083` | `540,566` | `207a178b88f1ca775f28ba5b24349a275c6e703cf47b3033d57a8f0c85745f08` | `inc_std = 0.953` (`0.986` ret), `F3_new = 0.467` |
| All 7 `CIE-GLM01` parent checkpoints | `<= 95,751` | unchanged | All 7 SHA-256 hashes verified byte-identical | Preserved intact |

**Live Theorem Correspondence Checks (`verify_all_glm02.py`):**
- Theorem 2.2(2) `metric_pcgrad_optimal`: `<g_old, -M^{-1} g_proj> = -2.275e+02 <= 0` (`PASS`)
- Theorem P2a `total_update_safe_proj_optimal`: `<g_old, Delta_safe> = -1.0000 <= -1.0` (`PASS`)
- Theorem 6.1(1) `nullspace_feasibility_iff`: `nullspace_ratio = 0.8976`, `cos_new_old = +0.4408`

---

## 7. Mathematical Questions Requiring Additional NEON Research (`CIE-FV04` / Follow-Up)

These five open mathematical questions emerged directly from failures and gaps observed in CIE-GLM02:

1. **Cross-Entropy Coherence Inflation on Converged Incumbents (Experiment 4, `P5_contradictory_trap`):** Under cross-entropy loss with a peaked incumbent distribution $p_\theta(y|x)$, random independent labels $y_i$ still yield strictly positive expected gradient polarization $\mathbb{E}[\sum_{i \neq j} \langle g_i, g_j \rangle] > 0$ because the score term $-\nabla_\theta \log Z_\theta(x)$ (or logit-temperature suppression) is shared across all samples. **Question for NEON:** Derive the exact decomposition of cross-entropy polarization into *confidence-suppression bias* versus *label-signal coherence*, and prove a bias-corrected $O(m)$ coherence estimator that is strictly $\le 0$ in expectation on arbitrary label-shuffled / contradictory traps.
2. **Tight Second-Order / Margin-Aware Channel Redundancy Bounds (Experiment 3 vs. 3b):** Theorem 7.2's first-order L1 norm bound (`5.83–13.00`) inverted actual channel redundancy on dense `chk02b` (3 of the top-5 L1-bound channels had negative LOO loss change `dL < 0` due to LayerNorm and workspace norm-alignment cancellation). **Question for NEON:** Formalize a post-LayerNorm / unit-sphere-projected channel pruning bound (or Hessian-diagonal Fisher sensitivity bound) that respects directional cancellation and predicts joint multi-channel pruning safety without $O(K)$ leave-one-out passes.
3. **Finite-Sample Generalization Bounds for Paired-UID Behavioral Retention Guards (Experiment 4, `P2`):** Enforcing `>= 0.95` paired-UID retention on a locked development set of size $n_{\mathrm{dev}} = 125$ failed to guarantee `>= 0.95` on the unseen sealed set (`0.921–0.927` on `P2`) under repeated adaptive rollbacks (adaptive selection bias over $T$ guard queries). **Question for NEON:** Given $n_{\mathrm{dev}}$ locked examples and $T$ adaptive verification queries, derive the minimum dev-panel retention floor $\rho_{\mathrm{dev}}(n_{\mathrm{dev}}, T, \delta)$ required to certify sealed paired retention $\ge 0.95$ with probability $1 - \delta$.
4. **Economic Stopping Under Unknown Generalization Gap (Experiment 4, `P3_gift_transfer`):** In `P3`, local training coherence (`+0.861`) and trust-region predicted training descent (`+0.081`) were both strongly positive, yet held-out OOD accuracy stayed below zero-shot (`0.575` vs `0.600`). **Question for NEON:** Under `CIE-EDO`, characterize the minimum cheap validation-vs-training gradient inner product $\langle g_{\mathrm{train}}, g_{\mathrm{val}} \rangle$ needed to certify *out-of-distribution* break-even improvement $J(a) > J(\mathrm{ABSTAIN})$ before committing to an 80-unit active update trajectory.
5. **Multi-Constraint Safe Projection Capacity Threshold vs. Asymmetric Slot Growth (Experiment 1 & 3b):** In Experiment 3b, 2 safely reclaimed channels (`0.66%` of params) preserved `0.986` retention but capped `F3` learning at `0.467`, whereas full-parameter `Arm5` reached `0.750` at `0.959` retention. **Question for NEON:** Characterize the exact trade-off between the codimension of the incumbent constraint set, the number of asymmetrically reactivated rank-1 slots $k$, and the achievable new-task descent rate under Theorem P5b.
