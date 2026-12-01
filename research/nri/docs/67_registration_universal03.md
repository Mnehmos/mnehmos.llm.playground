# 67 — Registration: CIE Universal-03, Stage 1: preventive developmental supervision, dense early monitoring, validated diagnostics, optimizer-state intelligence and functional matching

**Status.** Committed **before** any Universal-03 outcome is computed. Done beforehand:
- Part A, the record corrections (doc 66 §66.7);
- panel construction (`runs/u3/manifest.json`);
- a crash-only smoke test (tiny budgets, scratch directory, outcomes not read).

**Authority.** The owner's Universal-03 directive (29 November 2026).

**Reviewed before design:**
- PR #61 (specialist Universal-02). It independently confirms the R2 single-output ceiling. In its matched nonlinear
  screen, fixed protection with analytical fitting qualifies 36/36, against 16/36 for conventional training, and learned
  supervisors are not better.
- PRs #58–60 (Agents A, B, C):
  - #58 (A14-ADS): replay and a random-action control match the ADS arms; a training-development alarm leads
    failure by about 95 updates.
  - #59 (C13): rule-based ADS reaches 27/96, against 8/96 for an initially learned supervisor; recurrent checks catch
    failures that ordinary outputs miss.
  - #60 (B13): ADS helps, but fixed replay and analytical fitting rival it; a tiny weight change breaks repeated
    computation while one-pass answers stay correct.

These shape the design. Every comparison includes replay and analytical baselines, magnitude-matched controls and a
repeated-computation (chain) test.

**Standing rules.**
- PyTorch 2.15, 1 thread, deterministic, at most 3 workers.
- Historical learners and optimizer states are read-only.
- **New** sealed panels (§67.1) are evaluated once per run.
- Negative results are preserved. No promotion. No merge.

## 67.0 Scope of Stage 1, and what is deferred

The directive asks for preventive supervision, dense early monitoring and corrected functional matching first, with
staged screening before expensive replication. **Stage 1 executes Experiments F, B, D (partial), E, G (partial) and C.**

**Stage 2 (H, I, full G, replication) is not run here.** It is registered after Stage 1 screens which arms deserve it:
- the developmental-judgment benchmark (H);
- expansion versus reorganisation economics (I);
- replication over new seeds;
- the full 18-cell matrix on additional substrates.

**Phase IX (doc 62)** is not started. It needs explicit authorisation, and no proxy is substituted.

**Learners.** The 18 actual Universal-02 learners (doc 65 §65.0), loaded from the same files, with the same hashes
(manifest):

| type | learners | optimizer state |
|---|---|---|
| T | 6 | historical AdamW state at step 6,000 |
| P | 4 | none exists |
| H | 4 | historical decoder AdamW state |
| HT | 4 | historical AdamW state (all parameters) |

**Recurrent, procedural and self-modifying learners: omitted.** No matched substrate exists locally (doc 65 §65.6 G).
Recurrent *execution* of the incumbent function is tested by chaining instead (§67.2).

**Task.** As in Universal-02: the old F = M·A·S on interface W_U is preserved, and the new G = (M·A + S) mod 13 is
acquired on a separate interface V. Both are jointly satisfiable.

## 67.1 Panels (disjoint from every Universal-02 panel; `runs/u3/manifest.json`)

**Carried over from Universal-02:**
- D_new: 2,048 familiar prompts (learner training data);
- B_old: 256 familiar prompts (supervisor observations);
- monitor: 512 familiar + 512 unseen (analysis only).

The Universal-02 sealed panels are **not reused**.

**New panels:**

| panel | contents | role |
|---|---|---|
| `cal` | 512 familiar | labels for the trained preventive predictor; never an exam |
| `val` | 512 familiar + 240 unseen | ground truth for diagnostic validation (Experiment F) |
| **sealed-3** | 1,024 familiar + 512 unseen | evaluated once per development run at the end, plus once at t = 0 for the baseline |

The sealed-3 index-list SHA256 is **`aec96672db5e6cd86bcba40015dd6f3da915a9e96aa0f7df3c6c9c5f9d41a86e`**.

## 67.2 Recurrent execution (chains)

Chaining feeds the model's own answer y back as the canonical mass of the next prompt, keeping the rendering otherwise
unchanged, for 8 steps.
- **Chain exactness** is the fraction of chains whose 8 predictions all equal the true chain.
- **Chain agreement** is the fraction identical to the t = 0 network's chain.

The chains start from sealed-3 familiar prompts for the final exam, and from val prompts for Experiment F ground truth.
The supervisor's chain diagnostic starts from B_old prompts.

## 67.3 Experiment F: validate diagnostics before any intervention uses them

**Test networks** (10 per learner, 180 in total; `sci/u3.py diag`):

| variant | expected status |
|---|---|
| intact | harmless |
| residual-stream orthogonal rotation | harmless: exact in real arithmetic, since TinyTyped has no LayerNorm |
| MLP neuron permutation with positive rescaling | harmless: exact |
| expansion trained 200 updates | productive: old function exact |
| tensor-relative noise 0.003 | unknown |
| tensor-relative noise 0.03 | unknown |
| unrestricted development for 5 updates | unknown |
| unrestricted development for 25 updates | damaging |
| unrestricted development for 100 updates | damaging |
| critical-head ablation | damaging |

**Ground truth: "degraded"** if any of the following holds on the val panels:
- val familiar old accuracy falls more than 0.02 below the learner's intact value;
- val unseen old accuracy falls more than 0.02 below;
- chain exactness falls more than 0.05 below.

**Diagnostics** (B_old only, plus a stored t = 0 copy where needed, which is charged), with flag rules fixed now:

| diagnostic | flag rule |
|---|---|
| raw-interface agreement with t = 0 | < 0.99 |
| KL to t = 0 logits | > 0.02 |
| h drift | > 0.05 |
| label-probe drop (one-hot ridge, half/half) | > 0.05 |
| logit-probe recoverability (refit to t = 0 logits, half/half) | < 0.99 |
| activation-reconstruction residual (LS h → h₀) | > 0.1 |
| causal-dependency L1 (ablation profile, 64 prompts) | > 0.5 |
| operand-recombination agreement (256 recombined prompts vs the t = 0 copy) | < 0.99 |
| chain agreement (32 chains vs the t = 0 copy) | < 0.95 |

**Measures:** TPR, FPR and AUC against ground truth; false alarms on the harmless reorganisations; cost.

**Registered decision rule.**
- The gate diagnostic used by every preventive and reactive arm is **raw-agreement ≥ 0.995 and KL ≤ 0.02 on B_old**.
- It is accepted for intervention decisions only if, on Experiment F, the rule "raw-agreement < 0.99 or KL > 0.02"
  reaches TPR ≥ 0.90 and FPR ≤ 0.10.
- If it fails, the B gate is replaced, before B runs, by the F diagnostic with the highest AUC among those with
  FPR ≤ 0.10. This is documented as a registered contingency.

**Predictions (F).**
1. **h drift false-alarms** on the residual rotation in ≥ 90% of learners: it measures coordinates, not computation.
2. **Raw agreement, KL, logit probe, reconstruction residual and dependency L1 raise no false alarms** on rotation,
   permutation-scale or trained expansion in ≥ 90% of cases.
3. **The label probe is weak.** It shows the lowest AUC among output-level diagnostics, so a weak probe is not taken as
   absence of information (Universal-02's error).
4. **Chain agreement or recombination detects damage that raw buffer agreement misses** in at least one case: repeated
   computation and new operand combinations are stricter tests, as PRs #59 and #60 report.

## 67.4 Experiments B, D, E and G: development (`sci/u3.py dev`)

**Common settings.**
- K = 500 developmental update opportunities; batch 256 from D_new; AdamW lr 1e-3, weight decay 0.01.
- **Two parameter groups:**
  - group 0 is the learner, subject to supervision;
  - group 1 is the new interface V and any new units, which cannot change old outputs.
- **Historical moments are loaded** (except where an E arm changes them).
- **Dense logging:**
  - every update for t ≤ 100, then every 5 updates;
  - monitor accuracies, chain and recombination agreement, weight distance and momentum norm.

**Proposal–preview mechanics (gated arms).**
- The optimizer computes a proposal δ on a snapshot. **Nothing persists until a decision is made.**
- If a candidate is accepted, the parameters move by the candidate and the updated moments are kept.
- If all candidates are rejected, the parameters **and** optimizer state are restored. V still takes its own step,
  since V cannot affect old outputs.
- Rejected proposals, previews, gradients, HVPs, snapshots and rollbacks are all charged.

**Arms.**

| arm | class | description |
|---|---|---|
| `unres` | conventional | ordinary AdamW |
| `head` | fixed protection | only V trains |
| `expand` | strong baseline (D) | 64 null-space units (as Universal-02) |
| `replay` | strong baseline | new loss + old CE on B_old |
| `adaptive_replay` | D | replay weight doubled or halved every 5 updates from gate observations |
| `reactive` | reactive supervision | every 5 updates, check the gate; on violation, roll back to the last good snapshot and halve the learner lr |
| `predictive` | predictive supervision, second-order constrained (D) | predict buffer KL after α·δ by second-order Taylor (gradient + Hessian-vector product), with **no execution preview**. Take the largest α ∈ {1, ½, …, 1/64} predicted within the KL budget; otherwise reject |
| `prevent` | **preventive supervision (programmed)** | preview candidates in order (raw δ; **redirect** δ′ = δ − β∇KL, a Polyak step back toward the t = 0 outputs; ½δ′; ¼δ′) and accept the first that passes the gate; otherwise reject |
| `trust_kl` | functional trust region (D) | preview δ, ½δ, …, δ/64, with no redirect. Isolates redirect from shrinkage |
| `researcher` | researcher-directed ADS | `prevent` + replay, my a priori combination |
| `temp_release` | temporary protection and controlled release (D) | only V for t ≤ 200, then `trust_kl` |
| `refit5` | compensating readout (D) | least-squares refit of the maintained old interface every 5 updates |
| `transport5` | observation-derived transport (D) | as Universal-02, every 5 updates |
| `gpm` | gradient projection (D) | as Universal-02 |
| `lr_matched` | **control** | AdamW with the learner lr × the mean accepted/proposed norm ratio of the same learner's `prevent` run |
| `mag_matched` | **control** | own proposals scaled by the per-step scale sequence of the same learner's `prevent` run: same magnitudes, no redirect, no choice |
| `prevent_trained` | **trained ADS, within run** | a 2-layer MLP predicts the calibration-panel agreement drop of each candidate from cheap features (log norm, log relative norm, scale, kind, t/K, group shares). It accepts the first candidate (δ, ½δ, ¼δ, ⅛δ) with predicted drop ≤ 0.005, with no preview. It is trained leave-one-learner-out on candidates logged (with calibration outcomes, charged) during the other 17 learners' `prevent` runs |
| `prevent_hybrid` | **hybrid ADS, within run** | the same predictor screens: predicted ≤ 0.001 is accepted without preview; ≥ 0.02 is skipped; otherwise the candidate is previewed with the programmed gate |
| `opt_fresh`, `opt_reset_m`, `opt_reset_v`, `opt_rescale_v` | optimizer state (E) | `unres` with fresh moments; first moment zeroed; second moment and step zeroed; second moment × 100 |
| `opt_adaptive` | optimizer-state supervisor (E) | at t = 0, preview the first proposal under historical and fresh states, and keep the one with lower buffer KL per unit of new-loss decrease |
| `opt_freshdir_histnorm`, `opt_histdir_freshnorm` | E displacement-matched controls | fresh direction with the `unres` run's per-step norms, and historical direction with the `opt_fresh` run's per-step norms |

**Pass order.** `lr_matched`, `mag_matched`, `prevent_trained`, `prevent_hybrid` and the two E-matched arms run in pass
2, after pass 1 and the predictor fit. E arms run only for learners with historical state (T, H, HT).

**Measures** (sealed-3, once per run):
- **old retention** (maintained interface), familiar and unseen;
- **new acquisition**, familiar and unseen;
- **chain exactness** (recurrent execution stability);
- **accessibility** (final logit-probe recoverability);
- **causal integrity** (final dependency L1);
- **plasticity** (weight distance overall and per group; **substantial movement** is weight distance ≥ 0.05);
- **numerical preservation:** max |Δlogit| against t = 0 on sealed-3, and the prediction-identity fraction;
- **cost:** all counters, with predictor training reported separately;
- **regret:** best arm score per learner minus the arm's score, with S as in Universal-02;
- **false alarms and missed deterioration:** reactive and gate decisions against the monitor.

**Criteria.**
- **Original (Universal-02):** sealed familiar old ≥ base − 0.01, unseen old ≥ base − 0.02, and new familiar ≥ 0.90.
- **Stronger (registered now):** the original, **and** new unseen ≥ 0.90.

**Predictions (B, D, E, G).**
1. **Dense monitoring (`unres`).** Monitor familiar old accuracy falls below 0.95 within the first 10 updates in
   ≥ 75% of T, P and H learners. Buffer raw agreement falls below 0.99 at or before that update in ≥ 90% of learners.
2. **Preventive supervision preserves.** In `prevent`, sealed familiar retention is ≥ 0.98 in ≥ 75% of the learners of
   every type. New familiar acquisition is lower than in `unres`.
3. **Intervention is not merely a smaller learning rate.** Median S of `prevent` exceeds both `lr_matched` and
   `mag_matched` in ≥ 3 of 4 types.
4. **Redirect matters.** `prevent` has higher new familiar acquisition than `trust_kl` at retention no more than 0.01
   lower, in ≥ 3 of 4 types.
5. **Preview beats prediction.** `predictive` retains less than `prevent`: median ret_f lower in ≥ 3 of 4 types.
6. **Reaction is too late.** `reactive` retains less than `prevent` (median ret_f lower in ≥ 3 of 4 types), because
   damage occurs within 5 updates.
7. **Learned judgment is no better (G).**
   - `prevent_trained` retains less than `prevent`: more false acceptances, with median ret_f lower in ≥ 3 of 4 types.
   - `prevent_hybrid` stays within 0.01 of `prevent` retention with fewer previews.
8. **Stronger criterion (exploratory count).** Reported per arm. No prediction of which arm leads.
9. **Optimizer state (E).**
   - H acquires less with historical than with fresh moments (replicating Universal-02).
   - The effect is called **magnitude-driven** if `opt_freshdir_histnorm` acquisition is within 0.05 of `unres`
     (historical), and **direction-driven** if `opt_histdir_freshnorm` is within 0.05 of `opt_fresh`.
   - `opt_adaptive` chooses fresh for ≥ 3/4 H learners.
10. **Substantial movement with preserved computation.** At least one gated arm reaches weight distance ≥ 0.05 with
    sealed retention ≥ 0.99 and chain exactness within 0.05 of base, in at least one learner. Exploratory.

## 67.5 Experiment C: corrected R2b, functional matching (`sci/u3_match.py`)

**Learners and interfaces.** All 18 learners. V is set to the analytical least-squares solution on D_new features
(0 updates), so new-task actions on other groups have a meaningful readout.

**Actions.**
- Each action is a unit direction restricted to one of 13 groups: 8 attention heads, MLP in, MLP out, embeddings,
  W_U and **V**.
- The directions are **new**-task descent, **joint** (new + old) descent, **destructive** old-task ascent, and
  **random**.
- **Nonintervention** is included.
- The magnitude is chosen so that **one** displacement measure hits a fixed target:

  | measure | target |
  |---|---|
  | absolute parameter norm | 1.0 |
  | relative parameter norm | 0.05 |
  | output displacement (RMS of both heads' logit change on B_old) | 0.5 |
  | internal representational displacement (relative h change on B_old) | 0.05 |
  | computational-dependency displacement (ablation-profile L1 on 64 B_old prompts) | 0.2 |

- Unreachable targets are recorded as unmatched. For example, V cannot move h.

**Outcomes.** Δnew (V) and Δold (W_U) accuracy on the monitor panels (1,024 prompts). The composite is their sum;
there is no ceiling, because the interfaces are separate.

**Predictors** (calibration panel only):

| predictor | type | description |
|---|---|---|
| p1 | first-order | −g_cal·δ |
| p2 | second-order | p1 − ½δᵀHδ (Hessian-vector product) |
| p3 | preview | actual composite accuracy change on the calibration panel |
| q1 | trained | MLP on (p1, p2, log α, log relative norm, metric, direction, group), leave-one-learner-out |
| h1 | hybrid | tanh(p2) + learned residual, leave-one-learner-out |
| analytical | certificate | V-group actions change old outputs by exactly 0 |

**Costs.** Matching evaluations, gradients, HVPs and previews are all charged.

**Predictions (C).**
1. **Functional matching improves prediction.** Median Spearman of p1 and p2 is higher under output- or hidden-matching
   than under absolute- or relative-parameter matching, in every type.
2. **Preview is best, and second order helps.** p3 is the best predictor (median ρ) in every type × metric cell; p2 > p1;
   q1 and h1 do not exceed p3.
3. **Beneficial actions exist and preview finds them.** Every learner has beneficial actions (composite > 0). p3's top
   choice is beneficial in ≥ 90% of learner × metric cells.
4. **The analytical certificate is exact.** V-group actions change old accuracy by exactly 0.

## 67.6 Interpretation rules

- With 4–6 learners per type, everything is descriptive.
- "Clear" means every learner of one condition exceeds the median of the other.
- No population claim is made, and no claim that a construction type is superior.
- Researcher-supplied mechanisms are labelled as such: `researcher`, `prevent`'s redirect rule, expansion, and the
  supplied V least-squares initialisation in C.
- No mechanism here is independently discovered, except where an arm's choices are learned (`prevent_trained`,
  `prevent_hybrid`, q1, h1).

## 67.7 Cost and outputs

**Estimated cost:** about 1.5 CPU-hours on 3 workers.

| component | runs |
|---|---|
| F | 180 test networks |
| B/D/E/G pass 1 | 322 runs |
| B/D/E/G pass 2 | 100 runs |
| C | 18 learners, about 190 actions each |

**Code:** `sci/u3.py`, `sci/u3_match.py`.

**Outputs:** `runs/u3/`, holding the manifest, diag, dev, pred, match and analyses. Results go in doc 68.

No developed learner is saved over a historical one, and none is promoted. A compact reproducibility package under
10 MB (source, compact results, hashes) is committed in the repository.
