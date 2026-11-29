# 65 — Registration: CIE Universal-02 (TinyTyped arm): active developmental supervision and computational plasticity

**Status.** Committed **before** any Universal-02 outcome is computed. The construction checks (§65.7) and a
crash-only smoke test (tiny budget, scratch directory, outcomes not read) were run beforehand.

**Authority.** The owner's Universal-02 directive (29 November 2026), together with the Universal Neural Research and
Active Developmental Supervision Directive.

**Standing rules.**
- One numerical environment: PyTorch 2.15, 1 thread, deterministic, at most 3 workers.
- Historical checkpoints and optimizer states are read-only. Copies are hash-verified.
- Sealed panels are evaluated **once per run**, at the end.
- Negative results are preserved.

## 65.0 What is being continued, and what is not available

**Universal-01's own endpoints are not in this session.**
- The branch `research/cie-universal-01` holds only a README.
- Its evidence archive (`CIE-Universal-01-evidence.zip`, 96 MB, SHA256 `1ddf9f99…`) and its source/results archive
  (3.6 MB, `896c14f1…`) were never uploaded here.
- Universal-01's polynomial learners and optimizers therefore **cannot be continued** in this session. Nothing here
  substitutes for them.
- The 3.6 MB source/results archive fits under the owner's upload limit. It would allow the polynomial arm to be
  re-executed; continuing from the stored endpoints would also need the 96 MB archive.

**What this registration continues instead.** Universal-01 states its own gap: *"no new transformer, fully learned
recurrent, unknown-chart or self-modifying system sampled."* This registration takes the directive's questions onto
the **transformer learners whose actual historical learner and optimizer endpoints are present**:

| type | learners | endpoint |
|---|---|---|
| **T** trained | `mass_only` and `neither` × seeds 304, 307, 311 (6). Seed 304 fails unseen renderings; 307 and 311 do not. | Historical role-swap networks: model reproduced bitwise; **AdamW state at step 6,000** (`resume.pt`) copied to `runs/u2/hist_opt/` with SHA256 recorded in `runs/u2/manifest.json` |
| **P** programmed | Design C, Design L, C-R1, L-R1 (4) | constructed; no optimizer history exists (fresh AdamW) |
| **H** hybrid | H_6301–6304: programmed Design C encoder plus trained decoder (4) | R2 checkpoints **with AdamW state** (decoder parameters only) |
| **HT** released hybrid | HT_6301–6304 (4) | R2 checkpoints **with AdamW state** (all parameters) |

**The "supplied coordinate system" here.**
- Universal-01 supplied an explicit polynomial chart. TinyTyped learners have **no supplied chart by default**: every
  supervisor works from native activations, buffers and Jacobian-free observations.
- The only supplied mathematical structure is the Design C residual layout (`construct.DIM`). It is offered to one arm
  (`gpm_supplied`), on the C-encoder learners only, as the supplied-versus-observed comparison of Experiment C.

## 65.1 Developmental task (identical for every learner)

**Old function.** F = M·A·S mod 13 on the original output interface W_U.

**New function.** G = (M·A + S) mod 13 on a **new** interface V: 13 × 64, reading the same final residual, initialised
N(0, 0.02²) with seed 6500.

Old and new targets are **jointly satisfiable**, which corrects the R2 design flaw (doc 64 §64.8).

**Panels** (seed 6500; disjoint by prompt index; sizes in the manifest):

| panel | contents | who may see it |
|---|---|---|
| D_new | 2,048 familiar prompts with G labels | the learner's training data |
| B_old | 256 familiar prompts (B32 = its first 32) | the supervisor's old-task observations: inputs, stored t = 0 logits and hidden states, old labels |
| Monitor | 512 familiar + 512 unseen | logged every 50 updates for the analysis; **never visible to any supervisor** |
| **Sealed** | 1,024 familiar + 512 unseen | evaluated once at the end of each run, plus once at t = 0 for the baseline |

The sealed index-list SHA256 is **`0e4d4f55cf59bf65790de8bea49f0bf1b8514fa8042172703b20c99f248c7901`**.

**Development settings.**
- K = 1,000 AdamW updates, batch 256 from D_new, lr 1e-3, betas (0.9, 0.999), weight decay 0.01, matched batch
  sequence (seed 6500).
- Only the new-task loss is used, except where an arm adds a term.
- **Historical moments** (exp_avg, exp_avg_sq, step) are loaded for every original parameter that has them. The
  registered lr and betas replace the historical schedule values.
- New parameters (V and any added units) start with fresh moments.

## 65.2 Arms (Experiments A, B, C, D, E)

| arm | experiment | description |
|---|---|---|
| `unres` | A conventional, B unrestricted | all parameters trainable |
| `unres_fresh` | control | as `unres`, but historical moments discarded (T, H and HT only) |
| `head` | A fixed protection | only V trains |
| `head_ls` | F analytical baseline | V = least-squares solution on D_new features; 0 updates |
| `expand` | D static expansion + structural protection | 64 new ReLU units reading h. Their output is projected onto null(W_U) after every update, so old logits are unchanged up to float error. Old parameters frozen. V trains |
| `expand_prog` | D programmed progressive selection | `head`; at t = 300, if the supervisor-observed new-task train accuracy is below 0.9, add the 64 units (as `expand`) |
| `replay` | B replay | new loss + old CE on B_old (256 prompts every update; compute charged) |
| `ewc` | B consolidation baseline | new loss + 100 · Σ F̂ᵢ(θᵢ − θᵢ⁰)², with F̂ the diagonal empirical Fisher on B_old normalised to mean 1 |
| `gpm` | B gradient projection (observation-derived) | each Adam *update* of qkv, o, W_in and W_out is projected out of the input-activation subspace capturing 99% of B_old activation energy at that layer. Embeddings and biases frozen |
| `gpm_tmp` | B temporary protection | `gpm` for 500 updates, then unrestricted |
| `refit100` | B readout compensation; E periodic | `unres`; every 100 updates the supervisor refits the old interface by ridge least squares (ridge 1e-6 · mean diagonal) from the current residual on B_old to the stored t = 0 logits |
| `refit_cont` | E "continuous" | refit every 10 updates |
| `refit_event` | E event-triggered | check B_old argmax agreement with t = 0 every 10 updates; refit if it is below 1.0 |
| `refit_delay` | E delayed control | a single refit at t = 1,000 |
| `refit_sham` | E sham control | the same procedure every 100 updates, but the target is the *current* old-interface logits, which carry no t = 0 information |
| `refit_disp` | E displacement-matched control | every 100 updates, a random W_U displacement with the norm the refit would have applied |
| `transport` | B computational transport | `unres` plus a frozen copy of the old MLP and W_U (cost: about 33k parameters). Every 100 updates, fit a linear map T from the current h to the t = 0 h on B_old. The old interface is old-MLP ∘ T. This preserves dependence on the old computation, not only the outputs |
| `refit32` | C information | `refit100` with B32 |
| `gpm32` | C information | `gpm` with subspaces from B32 |
| `gpm_supplied` | C supplied vs observed (C-encoder learners only) | protect the supplied residual coordinates `construct.DIM` (dims 0–50) on residual-reading maps (qkv, W_in); attention o and W_out frozen |
| `ads_researcher` | A researcher-directed ADS | `gpm` + `refit100`, chosen by me a priori |
| `ads_programmed` | A programmed ADS | rule-based, every 100 updates, observing B_old and D_new (costs charged; detail below) |

**`ads_programmed` rules.** Every 100 updates:
1. If B_old agreement < 1.0, refit.
2. If agreement after the refit is < 0.99, switch GPM on, with subspaces recomputed now. The projection covers linear
   weights only.
3. While GPM is on, if new-task train accuracy rose by less than 0.01 since the last check, switch GPM off.

**Construction observation (before outcomes).** For P learners, the 99%-energy subspaces are very small: W_out rank
2; P_L attention ranks 2–8. A few high-gain units dominate activation energy, so energy-based GPM protects little of
a programmed network's structure. This is kept as registered; it is part of what Experiment C tests.

**Trained and hybrid ADS within runs (Experiment A) are not run in this registration.** A per-step learned policy
needs counterfactual training data that does not yet exist. Supervisor intelligence is tested instead as **method
selection** (§65.6 F). A full in-run learned policy is deferred to a successor registration.

## 65.3 Measures (sealed, once per run)

**Outputs.**
- Old accuracy through the arm's maintained old interface: W_U, the refitted W_U, or the transport path.
- Raw W_U old accuracy.
- Retention: ret = min(old / base old, 1), for familiar and unseen separately.

**Plasticity.** New-interface accuracy, familiar and unseen. New-task training used familiar prompts only.

**Weights.** ‖θ − θ⁰‖ / ‖θ⁰‖, overall and per parameter group.

**Computational dependencies.** The ablation profile on 512 sealed familiar prompts. Each of the 8 attention heads is
zeroed in turn, and the MLP output is zeroed, and old-interface accuracy is measured under each ablation. The measure
is the L1 distance to the t = 0 profile.

**Accessible information.** A fresh ridge probe (with bias) is fit on B_old from r (the final residual) and from h
(pre-MLP), predicting the old one-hot target. It is applied to sealed familiar and unseen prompts. This is an upper
reference for what readout compensation can recover.

**Cost.**
- Learner forward and backward prompts, and the update count.
- Supervisor observation forwards, least-squares FLOPs, SVD count and supervisor wall time.
- Added parameters, including V and, where present, the new units and the transport copy.

**Joint success** requires all of:
- sealed familiar old ≥ base − 0.01;
- sealed unseen old ≥ base − 0.02;
- sealed familiar new ≥ 0.90.

**Score.** S = mean(ret_f, ret_u, new_f, new_u). **Intervention regret** = best S over the learner's arms minus the
arm's S.

## 65.4 Monitoring and detection (Experiment E)

Every 50 updates, the log records two kinds of quantity.

**Monitor accuracies** (analysis only, never seen by supervisors): old raw, old maintained, and new.

**Supervisor-visible internal signals on B_old:**
- raw argmax agreement with t = 0;
- relative logit drift;
- relative h drift;
- buffer-split probe accuracy of the old target (accessible information);
- weight distance.

**Detection analysis (in `unres`).**
- Exam failure is the first t at which monitor familiar old accuracy (raw) falls below 0.95.
- Each internal signal has a registered threshold: agreement < 0.99, logit drift > 0.1, h drift > 0.05, probe < 0.95.
- The lead time is the exam-failure t minus the signal t.

## 65.5 Registered predictions

1. **Conflict exists regardless of construction.**
   - In `unres`, sealed old familiar retention falls below 0.90 in at least half of the learners of every type.
   - New familiar accuracy reaches ≥ 0.90 in at least half of the learners of every type.
2. **Fixed protection preserves but does not acquire.** For `head` and `head_ls`, old retention is ≥ 0.999 by
   construction, and new familiar accuracy is < 0.5 in every learner. G is not linearly readable from features built
   for F.
3. **Expansion jointly succeeds** (`expand`) in at least 3 of 4 learners of P, H and HT, and in at least 4 of 6 T
   learners. Unseen new-task accuracy is higher for the C-encoder learners than for T: canonical variables generalise
   over renderings.
4. **Outputs are restorable only to the extent information is accessible.** In `refit100`, sealed familiar old
   accuracy is within 0.03 of the arm's own sealed familiar probe-r accuracy in at least 80% of runs.
5. **Transport preserves dependencies better than refit.** The median dependency L1 is lower for `transport` than
   for `refit100` in every type.
6. **Information matters.** Median ret_f for `refit32` is at least 0.05 lower than for `refit100`, and the same holds
   for `gpm32` against `gpm`.
7. **Supplied structure helps.** On C-encoder learners, median ret_f for `gpm_supplied` ≥ `gpm`, and new_f is no
   worse by more than 0.05.
8. **Temporal supervision (E).**
   - Retention: `refit_event` is within 0.01 of `refit_cont`, at lower supervisor cost.
   - Delay: `refit_delay` retention is lower than `refit100`.
   - Controls: `refit_sham` and `refit_disp` retention is no better than `unres` (within 0.02).
   - Early warning: at least one internal signal crosses its threshold **before** monitor exam failure in at least
     75% of `unres` runs that fail.
9. **Supervisor intelligence (F).** The trained selector's median regret is **not lower** than the programmed
   selector's. Prediction 4 of R2 extended to supervisors.
10. **No universal winner (A).** No arm has the highest median S in every type. This is descriptive.
11. **Historical vs fresh moments** (`unres` vs `unres_fresh`): exploratory; no prediction.

**Interpretation rules.**
- With 4–6 learners per type, everything is descriptive.
- "Clear" means every learner of one condition exceeds the median of the other.
- No population claim is made, and no claim that one network type is superior.

## 65.6 Experiments F and G

**F: supervisor intelligence, as offline method selection over executed arms.**
- **Candidate arms:** `head_ls`, `expand`, `replay`, `gpm`, `refit100`, `transport`, `ads_researcher`,
  `ads_programmed`.
- **Observations available to a selector:**
  - B_old signals at t = 0;
  - B_old signals at t = 100 in that learner's `unres` run.

  No monitor or sealed quantity enters the features.
- **Selectors:**
  - **programmed:** always `expand`. This is the a priori structural rule, fixed now.
  - **trained:** 3-nearest-neighbour regression over the observation features. It predicts each candidate's
    *monitor* score from the other learners (leave-one-learner-out) and takes the arg-max.
  - **hybrid:** the programmed rule, unless the trained selector predicts a gain greater than 0.05.
- **Strong deterministic references:**
  - `head_ls` (the analytical solver);
  - the post hoc best fixed arm, which is an upper reference and is labelled as such;
  - the oracle.
- **Outcome:** regret on sealed S, and the joint-success count.

**G: cross-architecture transfer.**
- **Covered:** transformers, with construction diversity (T, P with two designs and two gain scales, H, HT).
- **Not covered here, with reasons:**
  - **Universal-01 polynomial networks:** archives not provided (§65.0).
  - **Recurrent networks:** no matched-task recurrent learner with stored endpoints is available locally (the S02/S03
    and B08–B12 archives are missing).
  - **Procedural networks:** the C10–C12 programs are not weight-space learners, and their B07 dependencies are
    missing.
  - **Self-modifying networks:** none exist in the record.

  See `research/cie_audit/DIRECTIVE_MATRIX.md`.
- **Independent check (`sci/u2_theorem.py`).** Universal-01's stated mathematical conclusion is checked numerically on
  fresh random instances, not on their endpoints:
  - old outputs are preservable by readout refit iff row(Y) ⊆ row(F′);
  - hidden reconstruction requires row(F) ⊆ row(F′).

## 65.7 Construction validation (done before outcomes; `runs/u2/validation.json`)

- **Forward pass:** the parts-forward used by every arm equals the model's own forward exactly (max difference 0) for
  all 18 learners.
- **Null-space protection:** with random new-unit outputs projected onto null(W_U), the relative change in old logits
  is ≤ 9e-7 (exactly 0 for P).
- **Optimizer states:**
  - T: 16 of 18 parameters have historical moments; the auxiliary role head (weight and bias) has none. *(Corrected during the sweep, with no outcome read: the first version said "the type embedding". The code is unaffected.)*
  - H: 5 (decoder only);
  - HT: 16.

  All shapes match.
- **Panels:** disjoint. The manifest records every source hash.
- **Buffer old accuracy:** 1.000 in all learners except T_neither_304 (0.746). That learner has imperfect old
  performance on familiar prompts as well, and retention is scored relative to its own baseline.

## 65.8 Cost and outputs

- **Runs:** 384 = 18 learners × 20–22 arms. About 15 ms per update, giving an estimated 1 CPU-hour across 3 workers.
- **Code:** `sci/u2.py`, `sci/u2_theorem.py`.
- **Outputs:**
  - `runs/u2/` (manifest, validation, per-run JSON with logs, events, costs and sealed results);
  - `runs/u2/analysis.json`.

  No model is saved over a historical one. Developed learners are not promoted.
- **Results** go in doc 66.
