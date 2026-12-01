# 69 — Registration: CIE Universal-10, Stage 1: constructive developmental supervision

**Status.** Committed **before** any Universal-10 outcome is computed. Done beforehand:
- `runs/u10/manifest.json`;
- a crash-only smoke test (30 updates, scratch directory, outcomes not read). The smoke test showed only that the
  ungated ablation can diverge, and divergence is now recorded as an outcome rather than a crash.

**Authority.** The owner's Universal-10 directive (29 November 2026).

## 69.0 Reviewed evidence and the gap this stage addresses

**Own record.**
- Doc 68: preventive gating of AdamW proposals preserves by rejecting nearly every proposal. The **bottleneck is
  constructing productive changes, not judging them.** The gate is blind to damage it does not observe.
- Doc 66 §66.7: only expansion achieved joint success, and only 3 of 384 runs generalised the new task to unseen inputs.

**PRs #64–88 (specialist, Agents A/B/C, supplementals).**
- **Universal-04 (PR #64 and later):** feasibility theory. A first-order preserving descent direction exists **iff**
  the new-loss gradient has a nonzero projection onto ker DF_old. Counterexamples separate local infeasibility, global
  incompatibility, path disconnection and optimizer failure.
- **Universal-05 to 09:** frozen native backbones with external readouts; Sherman–Morrison preflight; programmed preview
  pruning saves about 70% of materialisations; learned static ordering degenerates to fixed ordering.
- **A16/A17:** expansion 9/9 versus at most 8/9 for every other policy. Native embedding arithmetic was found by ordered
  pair search (e₁₄ = 2e₁₀ − e₁₃), with exact preservation.
- **B15–B19:** repair economics; depth-3 edit paths are rare (2/24); measured lookahead.
- **C15–C17:** observation geometry (feature-leverage selection) beats random observation.
- **Supplementals 02–04:** informative observations can matter more than training. Finite observations cannot
  distinguish hypotheses that agree on all observed inputs.

**Common limitation.** Almost every positive result there uses frozen backbones, external readouts, supplied grammars
or expansion. **Native, in-place, preservation-constrained plasticity of the actual historical learners has not been
demonstrated.** That is the target of this stage.

## 69.1 Learners, task and examination

**Learners.** The same 18 actual learners and optimizer states as Universal-02 and -03 (T 6, P 4, H 4, HT 4), loaded
read-only. **Task:** as before, the old F on W_U and the new G on V.

**Budget.** K = 1,000 update opportunities, batch 256 from D_new, AdamW lr 1e-3 with historical moments. Two
parameter groups.

**Examination over the complete finite domain** (9,126 prompts). The unseen-rendering pool is exhausted by earlier
panels, and a finite domain allows exact certification.

| measure | definition |
|---|---|
| **old incumbent identity** | fraction of all 9,126 prompts whose predicted class equals the t = 0 prediction, reported for the whole domain, for prompts the supervisor **observed**, and for **unobserved** prompts (independent), with the unobserved unseen renderings separately |
| old accuracy | familiar and unseen |
| max \|Δlogit\| | largest logit change on the domain |
| **new acquisition** | accuracy of V on all 5,302 familiar prompts outside D_new (never trained on) and on all 1,776 unseen-rendering prompts |
| **chain exactness** | 256 chains of 8 steps, against the base value |
| weight distance | \|\|θ − θ₀\|\| / \|\|θ₀\|\| |

**Criteria.**
- **Original:** old familiar accuracy ≥ base − 0.01, unseen ≥ base − 0.02, new familiar ≥ 0.90.
- **Stronger:** the original, plus new unseen ≥ 0.90.
- **Exact incumbent:** domain identity = 1.000.

**Observations.** The supervisor observes only the **original network's outputs** on chosen inputs. It never sees old
labels, new-task labels outside D_new, or any examination quantity.

## 69.2 Experiment B: diagnosis before intervention (`diagnose`; cheap, about 5 s per learner)

| diagnostic | what it measures |
|---|---|
| d1 readout accessibility | least-squares V fitted on half of D_new, tested on the other half |
| d2 **first-order feasibility margin** | ‖P_ker J g_new‖ / ‖g_new‖ for 64 broad observations (Universal-04 §1). Zero would mean no first-order preserving descent exists *for these observations* |
| d3 **reclaimable capacity** | MLP units with zero activation on every domain prompt. This is an exact, full-domain certificate that they contribute nothing to the old function |
| d4 **observation leakage** | the first-order change on held-out observations (and on 64 domain prompts) caused by a step projected with the other half's kernel |
| d5 **curvature** along the projected direction | the old-output KL Hessian |

**Registered judgment rule** (applied before outcomes; it maps diagnosis to one method):
1. if d1 ≥ 0.90, use `head`;
2. else if d3 ≥ 8, use `reclaim`;
3. else if d2 ≥ 0.5 and d4_leak_domain ≤ 0.3, use `cproj_broad`;
4. else use `expand`.

It is compared against the post hoc oracle and fixed rules (always `expand`, always `cproj_broad`), by regret on score
S = mean(old identity domain, new familiar, new unseen) and by cost.

## 69.3 Arms (Experiments A, C, D, I)

| arm | class | description |
|---|---|---|
| `unres` | conventional | AdamW |
| `head` | fixed protection | V only |
| `expand` | expansion baseline (I) | 64 new units writing into null(W_U) |
| `reclaim` | **capacity reclamation (I, A)** | the d3 dead units are reinitialised and trained (input weights free; output columns projected into null(W_U)), with V. The old function is exact on the complete domain by construction; no growth |
| `replay` | baseline | |
| `prevent` | Universal-03 preventive gate | raw AdamW proposal, scales 1…⅛, at K = 1,000 |
| `cproj_buf` | **constructive (A)** | the AdamW proposal is projected onto ker J_O, the observed old-logit Jacobian. A Gauss–Newton **retraction** δ_c = −Jᵀ(JJᵀ)⁻¹(Z_O − Z_O⁰) repairs nonlinear drift. The candidate s·proj + retraction (s ∈ {1, ½, ¼, ⅛, 0}) is previewed through the validated gate on O. J is refreshed every 25 updates. O = 64 familiar buffer prompts |
| `cproj_broad` | constructive + **broad observation (C)** | O = 32 familiar + 32 **unseen-rendering** prompts (outputs only) |
| `cproj_design` | constructive + **designed observation (C)** | O = one prompt per rendering cell (mass unit × acceleration unit × force unit × order), plus unseen-value cells |
| `cproj_active` | constructive + **active, experience-driven observation (C, F)** | starts as broad. At each refresh, it queries 512 unlabeled candidates and adds the 8 whose current outputs deviate most from the original (KL), up to 128 |
| `cproj_relax` | **multistep, nonmonotone (D)** | per-step gate relaxed (agreement ≥ 0.90, KL ≤ 0.5) in a **recoverable branch**. Every 25 updates: 5 retraction iterations, then the strict gate. Pass means commit; fail means revert the branch to the last commit. The committed learner is what is examined |
| `cproj_nogate` | ablation | projection + retraction with no preview: construction without verification |

**Costs** (all charged): Jacobian rows, refreshes, projections, retractions, previews, candidate queries, commits and
reverts, learner forward and backward passes, supervisor seconds, added parameters.

## 69.4 Registered predictions

**Diagnosis (B).**
1. **Feasible changes exist.** d2 ≥ 0.5 in every learner: a first-order preserving descent direction exists for the
   observations. Universal-03's failure was inability to construct, not absence of a feasible change.
2. **Observations leak.** d4_leak_domain ≥ 0.3 in at least half of the learners: 64 observations do not constrain the
   domain, which predicts that constructive arms preserve observed prompts better than unobserved ones.
3. **Accessibility predicts readout-only acquisition.** Spearman(d1, `head` new familiar) ≥ 0.8.
4. **Reclaimable capacity helps.** Where d3 > 0, `reclaim` beats `head` on new familiar accuracy.

**Construction (A, C, D).**
5. **Constructive proposals pass the gate.** Median accepted updates for `cproj_broad` ≥ 10 × `prevent`.
6. **Construction yields productive plasticity with preserved observations.**
   - `cproj_broad` new familiar > `head` in ≥ 3 of 4 types, with observed-set identity ≥ 0.995.
   - Weight distance exceeds `prevent`'s in every type.
7. **Preservation leaks to unobserved inputs.**
   - For `cproj_buf`, unobserved identity < observed identity.
   - Broad, designed and active observation each give higher **unobserved-unseen** identity than `cproj_buf`.
8. **Experience improves asking (F).**
   - `cproj_active` has the highest unobserved identity among the constructive arms.
   - Its rejection rate in the last 250 updates is lower than in the first 250.
9. **Construction without verification is unsafe.** `cproj_nogate` diverges, or loses ≥ 0.05 domain identity, in at
   least half of the learners.
10. **Nonmonotone exploration (exploratory).** `cproj_relax` new familiar ≥ `cproj_broad`, with no lower committed
    identity.
11. **Exact certificate.** `reclaim` and `expand` have domain identity 1.000 in every learner. `head` too.
12. **Joint success without growth (exploratory).** Report the count of non-expansion arms meeting the original, stronger
    and exact-incumbent criteria. No direction predicted.
13. **Expansion at K = 1,000 replicates Universal-02** (H 4/4 original criterion).
14. **Judgment.** The registered diagnosis rule has lower median regret than always-`cproj_broad`, and its total cost
    (diagnosis + chosen arm) is below exhaustive evaluation of all arms.

**Interpretation rules.**
- Descriptive only; "clear" as in previous registrations.
- Supplied mechanisms are labelled: the kernel projection, retraction and gate are researcher-designed; designed
  observation uses supplied rendering structure.
- Learned components: none in this stage. The active selection is a programmed rule driven by accumulated
  deviations.
- **No recursive-self-improvement claim.** Any improvement of the supervisor's own mechanism here is a programmed
  accumulation of observations, not autonomous change of the mechanism.

## 69.5 Deferred to Stage 2 (registered after Stage 1)

- **Persistent integration (E):** one lineage acquiring several new tasks in sequence, using the mechanisms that pass
  Stage 1, with full checkpoints, optimizer states and hashes.
- **Learned and hybrid construction or observation policies (F), against programmed, cached and analytical
  alternatives.**
- **Experiments H and I** in full.
- **Recurrent and procedural substrates:** none matched locally.
- **Phase IX:** not authorised; no proxy substituted.

## 69.6 Outputs

- **Code:** `sci/u10.py`.
- **Data:** `runs/u10/`, holding the manifest, diag and runs (216 runs = 18 × 12).
- **Results:** doc 70.
- **Compact package** under 10 MB.
- No promotion; historical states are untouched.

## 69.7 Stage 1b addendum: complete-domain self-distillation (registered after partial Stage 1 results; labelled as such)

**Why it was added.** Partial Stage-1 results had been seen: all `cproj_buf` runs, all `cproj_broad` runs and the
baseline arms. The constructive arms preserve the old outputs **exactly on their observed prompts** but lose 14–55% of
them elsewhere. That matches Universal-04's warning that finite observations can be satisfied while the function
changes elsewhere.

**Question.** Is the failure *insufficient observation* rather than *absence of a feasible change*? The supervisor may
query the original network on **any** input (outputs only, no labels), and this domain is finite.

**Arms** (18 learners each, K = 1,000, otherwise as §69.3):

| arm | description |
|---|---|
| `distill_dom` | new loss + KL(original ‖ current) on a fresh random 256-prompt sample of the complete domain at every update. This is self-distillation over the whole input set (cf. Learning without Forgetting) |
| `distill_dom_gate` | the same, plus the validated preview gate on a fixed random 256-prompt domain sample, with scales 1…⅛ |

**Predictions.**
1. `distill_dom` domain identity is ≥ 0.98 median in every type, far above the constructive arms. In that case the
   Stage-1 failure is attributed to observation coverage.
2. Its new familiar accuracy exceeds `head` in ≥ 3 of 4 types.
3. It reaches the original joint criterion in at least one non-expansion learner (exploratory).

**Cost.** One extra 256-prompt forward and backward pass per update.

**Observed prompts.** These arms observe almost the entire domain, so the "unobserved" identity is computed over the
few never-sampled prompts and is reported as such.

## 69.8 Stage 2: persistent developmental lineages (registered before execution; informed by Stage 1 and 1b results seen so far)

**Lineages.**
- **Primary:** the actual **T_mass_only_307** with its historical AdamW state at step 6,000.
- **Secondary:** H_6301 (with its historical decoder state) and P_C (constructed; no optimizer history).
- No substitution: each lineage starts from the stored parent bytes recorded in the Universal-02 manifest.

**Curriculum.** Four new functions, each on its own new interface, acquired in sequence:

| task | function |
|---|---|
| G1 | M·A + S |
| G2 | M + A·S |
| G3 | M·S + A |
| G4 | (M − A)·S |

All are mod 13. Training uses 1,536 prompts of D_new; development uses the other 512. No examination quantity is
visible.

**Branches at every stage** (isolated, from the committed state):

| branch | description |
|---|---|
| `head` | readout only |
| `distill` | native in-place; complete-domain self-distillation of **every existing interface** (original W_U and all earlier heads); continues the committed optimizer moments |
| `reclaim` | dead native units that were not used before, freed and reused as a block writing into the null space of all earlier readouts |
| `expand` | 64 new units in that null space |

**Registered commit rule** (supervisor-visible quantities only: complete-domain output identity against the committed
state, which uses outputs, not labels; and development accuracy):
1. Commit the first branch in the economic order head → distill → reclaim → expand that has preservation exactly 1.0
   and development accuracy ≥ 0.90.
2. Otherwise commit the safe branch with the best development accuracy, if it beats `head` by ≥ 0.05.
3. Otherwise abstain to the readout.

**Saved per stage:** the checkpoint (native, heads, blocks, optimizer state), its SHA256 and the lineage record.

**Examination per stage** (independent of the commit rule where labels are involved):
- new-task accuracy on the 5,302 familiar prompts outside D_new and on all 1,776 unseen renderings;
- chain exactness against ground truth;
- identity of the original function and of every earlier function on the complete domain. Identity uses the same
  outputs the supervisor checks, so it is not independent; it is reported as a certificate, not a test.

**Predictions.**
1. **G1 commits.** On G1, T_mass_only_307 and H_6301 commit `distill` with identity 1.0. P_C commits `reclaim`.
2. **Persistent preservation.** In the primary lineage, the original function's identity and every earlier acquired
   function's identity stay 1.0 at every committed stage.
3. **Accumulated capability improves acquisition (F, exploratory).** For G2–G4, readout accessibility before
   development is higher than the parent's accessibility for the same task. The measure is development accuracy of a
   least-squares readout.
4. **Capacity shrinks.** The null-space dimension available to expansion and reclamation falls by up to 13 per acquired
   head (64 minus the readout rank). Committed growth or reclamation therefore becomes infeasible after about 3–4 heads.
5. **No false commits.** Every committed branch's examined new-task familiar accuracy is within 0.03 of its development
   accuracy.

**Not claimed.** No autonomous improvement of the developmental mechanism itself. The commit rule is programmed. Any
improvement across stages is in the learner's capabilities, not in the supervisor's algorithm.

## 69.9 Stage 1b-R: seed replication of complete-domain self-distillation (registered before execution)

**Why it was added.** Stage 2's G1 `distill` branch on T_mass_only_307 reached preservation 0.990. Stage 1b's
`distill_dom` on the same learner and task reached 1.000. The two differ in seed and in the training split, so
exactness may be seed-sensitive.

**Replication.** `distill_dom` is re-run on all 18 learners with **two new seeds**: 6901 and 6902. These change the
new-head initialisation, the batch order and the distillation samples. Everything else is identical.

**Predictions.**
1. The exact-identity outcome (0 changed predictions on the domain) replicates in ≥ 3 of 4 H learners at both seeds.
2. For T_mass_only_307, domain identity is ≥ 0.99 at both seeds. Exactness itself may not replicate.
3. Programmed learners fail again (identity < 0.5).

Results are reported per seed alongside the original.
