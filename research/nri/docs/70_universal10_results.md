# 70 — CIE Universal-10, Stage 1/1b/1b-R/2 results: constructive developmental intelligence on actual historical learners

**Registration.** Doc 69, committed before any outcome:

| part | section | commit |
|---|---|---|
| Stage 1 | §69.0–69.6 | `457c35d` |
| Stage 1b, registered after partial Stage-1 results and labelled so | §69.7 | `f93cd6d` |
| Stage 2 | §69.8 | `0120011` |
| Stage 1b-R (seed replication) | §69.9 | `d8a8d9b` |

**Code.** `sci/u10.py`, `sci/u10_persist.py`, `sci/u10_report.py`.

**Data.**
- `runs/u10/`: diagnosis, 270 runs, analysis, persistent lineages with checkpoints, optimizer states and hashes.
- `runs/u10_seed6901/` and `runs/u10_seed6902/`.

**Examination.** Over the **complete finite domain** (9,126 prompts). New-task accuracy is measured on the 5,302
familiar prompts outside the training pool and on all 1,776 unseen renderings. Chains count as ground truth.

**Terms, in plain language.**

| term | meaning |
|---|---|
| **identity** | the fraction of all possible inputs on which the network still gives exactly the answer it gave before; 1.000 means the old skill is untouched everywhere |
| **kernel projection** | changing the weights only in directions that, to first order, do not change the old outputs on the inputs the supervisor watches |
| **retraction** | a correction step that pulls those watched outputs back to their original values |
| **self-distillation over the domain** | while learning, the network is repeatedly shown random inputs and asked to keep producing its own original outputs on them. Only the original network's answers are used, never labels |
| **reclamation** | reusing internal units that are provably never active on any input |
| **expansion** | adding new units |

## 70.1 Central result

> **Native, in-place acquisition with exactly preserved computation was achieved, and it was achieved by the
> developmental system *using its own original computation as the teacher* over the complete input space.**
>
> - **Self-distillation over the domain, in hybrids (all parameters trainable, no growth).** At three seeds, H
>   learners acquired the new function (familiar 0.96–0.97, unseen 0.79–0.84). **Zero** predictions changed on all
>   9,126 inputs in 4, 3 and 4 of 4 learners, and chains stayed intact. The joint criterion was met in 4, 3 and 4 of 4.
> - **Trained learners keep the skill but not exactly.** In T learners self-distillation keeps identity at about 0.99
>   and meets the joint criterion in 2 of 6 at every seed. Exactness replicates **at one seed only**: T_mass_only_307
>   had 0 changes at seed 6900 (with new unseen 0.90) but 25 and 15 changes at the other two.
> - **Reclamation in programmed learners (corrected implementation).** Bitwise-exact preservation (max |Δlogit| = 0)
>   **without growth**, with new familiar 0.971 and **unseen 0.946** in P_C and P_C_R1. That meets the stronger
>   criterion, using units certified unused on the whole domain.
> - **The constructive supervisor failed as a construction method.** It projected optimizer proposals into the kernel
>   of the observed old outputs and retracted toward them. It kept old outputs exactly on its observations (identity
>   1.000), while identity on unobserved inputs ranged 0.39–1.00 (median 0.58–0.94 by arm). A finite observation set was satisfied while the function changed
>   everywhere else. Choosing observations more broadly, by design, or actively reduced but did not remove the leak.

## 70.2 Experiment B: diagnosis before intervention (cheap: 80 s for all 18 learners)

| type | d1 readout access | d2 first-order feasibility margin ‖P_ker g‖/‖g‖ | d3 dead units (domain-certified) | h rank on domain |
|---|---|---|---|---|
| T | 0.28–0.51 | **0.94–0.96** | 10–77 | 64 |
| HT | 0.50–0.56 | 0.51–0.73 | 1–2 | 64 |
| H | 0.50–0.56 | **0.05–0.07** | 2–6 | 27 |
| P (C designs) | 0.43 | **0.04–0.14** | **224** | 27–29 |
| P (L designs) | 0.41–0.42 | **0.0006** | **204** | **6** |

**Verdicts.**
1. **Prediction 1 (d2 ≥ 0.5 everywhere): NOT SUPPORTED.**
   - In programmed and hybrid learners almost the entire new-task gradient lies in directions that change old outputs
     on the observations.
   - This is the structural reason Universal-03's gate rejected them. A first-order preserving direction exists, but
     it is a small fraction of the gradient.
   - The prediction itself was wrong. But the diagnosis did distinguish the two causes it was meant to separate. "No
     feasible change" was false everywhere, since the margin is never 0. "Too little feasible change for the
     optimizer" was true for P and H.
2. **Prediction 2 (d4 leakage ≥ 0.3 in half the learners): NOT SUPPORTED.**
   - Leakage was ≤ 0.22. First-order leakage **underestimates** what happens over 1,000 updates.
   - The diagnostic is local; the failure in §70.3 is cumulative and nonlinear.
3. **Prediction 3 (accessibility predicts readout-only acquisition): SUPPORTED** (ρ = 0.83).
4. **Prediction 4 (reclaimable capacity helps): SUPPORTED** wherever d3 > 0. The largest gain is in P (0.97 vs
   0.43).

**Registered judgment rule** (diagnosis → method), against the post hoc oracle:
- **Regret:** median 0.073, against 0.36 for always-`cproj_broad`. The registered prediction holds.
- **Cost:** 1,572 s + 80 s of diagnosis, against 37,386 s for exhaustive evaluation of every arm.
- **But it is worse than "always expand"** (median regret 0.032). The rule sent T learners to reclamation, while the
  oracle prefers distillation, which the rule did not include because Stage 1b was registered later.

## 70.3 Experiments A, C and D: construction, observation and multistep paths

Values are medians.

| arm | T: identity / unobserved-unseen / new_f / new_u / W | P | H | HT | joint |
|---|---|---|---|---|---|
| `unres` | 0.33 / 0.31 / 0.77 / 0.65 / 0.27 | 0.17 / 0.12 / 0.30 | 0.24 / 0.18 / 0.55 | 0.70 / 0.38 / 0.96 | 0 |
| `head` | 1 / 1 / 0.33 / 0.27 / 0 | 1 / 1 / 0.45 | 1 / 1 / 0.51 | 1 / 1 / 0.46 | 0 |
| `expand` | 1 / 1 / 0.54 / 0.41 / 0 | 1 / 1 / 0.74 / 0.67 | 1 / 1 / 0.94 / 0.89 | 1 / 1 / 0.88 / 0.63 | **8** |
| `reclaim_fixed` | **1 (Δlogit 0)** / 1 / 0.50 / 0.39 | **1 / 1 / 0.75** (C: 0.97 / 0.95) | 1 / 1 / 0.55 | 1 / 1 / 0.47 | **2 (strong 2)** |
| `replay` | 0.82 / 0.71 / 0.83 / 0.68 / 0.28 | 0.24 | 0.64 / 0.40 / 0.92 | 0.84 / 0.43 / 0.96 | 0 |
| `prevent` | 0.99 / 0.97 / 0.27 / 0.24 / 0.007 | 1 / 1 / 0.44 | 1 / 1 / 0.51 | 0.97 / 0.86 / 0.50 | 0 |
| `cproj_buf` | 0.63 / 0.54 / 0.39 / 0.25 / 0.18 | 0.71 / 0.48 | 0.53 / 0.30 | 0.61 / 0.22 | 0 |
| `cproj_broad` | 0.65 / 0.63 / 0.50 / 0.37 / 0.25 | 0.65 / 0.69 | 0.57 / 0.55 | 0.81 / 0.57 | 0 |
| `cproj_design` | 0.61 / 0.58 / 0.47 | 0.76 / 0.67 | 0.55 / 0.37 | 0.69 / 0.30 | 0 |
| `cproj_active` | 0.87 / 0.84 / 0.23 | 0.76 / 0.78 | 0.90 / 0.93 | 0.98 / 0.93 | 0 |
| `cproj_relax` | 0.72 / 0.69 / 0.54 | 1 / 1 / 0.43 | 1 / 1 / 0.50 | 0.89 / 0.74 | 0 |
| `cproj_nogate` | **diverged 17/18** | | | | 0 |
| **`distill_dom`** (1b) | 0.993 / — / **0.83** / 0.76 / 0.30 | 0.22 (fails) | **1.000 / — / 0.96 / 0.82 / 0.010** | 0.993 / — / 0.97 / 0.63 | **10 (exact 5, strong 1)** |
| `distill_dom_gate` (1b) | | | | | 2 |

**Verdicts.**

| # | prediction | verdict | detail |
|---|---|---|---|
| 5 | constructive proposals pass the gate | **SUPPORTED** | `cproj_broad` accepted a median of 209 updates against 0.5 for `prevent` |
| 6 | construction yields productive plasticity | **NOT SUPPORTED** (2 of 4 types) | `cproj_broad` new_f exceeds `head` in T and HT only. Observed-set identity is 1.000, and weight distance exceeds `prevent`'s in every type. **Moves were accepted, but they bought acquisition at the cost of the unobserved function** |
| 7 | preservation leaks to unobserved inputs | **SUPPORTED** | `cproj_buf`: observed 1.000, unobserved 0.58, unobserved-unseen 0.34. Broad (0.61), designed (0.42) and active (0.91) observation each raise unobserved-unseen identity |
| 8 | experience improves asking | **PARTIALLY SUPPORTED** | `cproj_active` raised unobserved identity to 0.90 but was not the highest; `cproj_relax` reached 0.94. Its 128 accumulated observations led to rejecting 78–99.6% of proposals, so it preserved mainly by refusing, like `prevent`. *Deviation:* per-window rejection rates were not logged, so the registered first-versus-last-250 comparison could not be made |
| 9 | construction without verification is unsafe | **SUPPORTED** | `cproj_nogate` diverged in 17 of 18 learners, and all 18 lost ≥ 0.05 identity |
| 10 | nonmonotone exploration | **SUPPORTED as registered, with a caveat** | `cproj_relax` acquired at least as much as `cproj_broad` at no lower committed identity. In P and H its strict checkpoints mostly failed and the branch reverted to the parent (identity 1.000, acquisition at readout level). Recoverable exploration protected the committed learner exactly as designed, but rarely produced a committable state |
| 11 | exact certificate | **SUPPORTED after correction** | head 18/18, expand 18/18, `reclaim_fixed` 18/18 with max \|Δlogit\| = 0. The original `reclaim` arm was not exact (§70.7) |
| 12 | joint success without growth (exploratory) | **ACHIEVED** | `distill_dom` 10, `reclaim_fixed` 2 (both strong), `distill_dom_gate` 2. No constructive (`cproj`) arm succeeded |
| 13 | expansion replicates Universal-02 | **SUPPORTED** | H 4/4 |

**Stage 1b verdicts.**
1. **Distillation identity ≥ 0.98 in every type: 3 of 4 types.** It fails in P (0.22). Programmed learners break
   under the first AdamW steps (doc 68), and distillation cannot repair them. That is a diagnosis of **inappropriate
   optimization method**, not of missing observations.
2. **New familiar accuracy above `head` in ≥ 3 of 4 types: SUPPORTED.**
3. **Joint success in non-expansion learners: SUPPORTED** (10).

**Stage 1b-R (seed replication).**
- **Exact identity in ≥ 3 of 4 H at both new seeds: SUPPORTED** (3 and 4).
- **T_mass_only_307 identity ≥ 0.99 at both: SUPPORTED** (0.9973 and 0.9984). Exactness itself did not replicate.
- **P fails: SUPPORTED.**

## 70.4 Experiment E: persistent lineages (Stage 2; actual parents; isolated branches; registered commit rule)

| lineage | G1 | G2 | G3 | G4 | original identity / earlier identities at every stage |
|---|---|---|---|---|---|
| **T_mass_only_307** (primary) | expand (best safe; exam 0.65 / 0.52) | reclaim (best safe; 0.23) | abstain | abstain | **1.000 / 1.000** |
| H_6301 | **distill, qualified** (exam 0.94 / 0.75) | expand (0.70 / 0.48) | expand (0.69) | expand (0.65) | **1.000 / 1.000** |
| P_C | **reclaim, qualified** (exam 0.94 / 0.89) | expand (0.68 / 0.57) | expand (0.66) | expand (0.62) | **1.000 / 1.000** |

**Verdicts.**
1. **G1 commits: 2 of 3.** H and P committed as predicted. In T, the distill branch reached preservation 0.990 with a
   different seed and split than Stage 1b. The strict commit rule rejected it, which is consistent with §70.3's seed
   sensitivity.
2. **Persistent preservation: SUPPORTED.** The original function and every earlier acquired function stayed at
   identity 1.000 through every committed stage in all three lineages.
3. **Accumulated capability improves acquisition: MIXED.**
   - Readout accessibility of later tasks rose above the parent's in **T** (+0.02 to +0.02) and especially **P**: G3 0.377
     vs 0.229, G4 0.277 vs 0.135. The units reclaimed for G1 are partly reused by later tasks.
   - It **fell** in H (G2 0.281 vs 0.338) after the native distill commit.
4. **Capacity shrinks: SUPPORTED.** The null space available to growth or reclamation fell 51 → 38 → 25 → 12, exactly
   13 per acquired head. Dead units were consumed in one stage: P_C used 224 for G1, then had 0.
5. **No false commits: SUPPORTED.** Every committed branch's examined familiar accuracy was within 0.03 of its
   development accuracy.

**Later tasks (G2–G4) were not qualified by any branch in any lineage within 1,000 updates.**
- Distillation reached development ≥ 0.91 in H but at preservation 0.93–0.98, so the rule rejected it.
- Expansion reached 0.63–0.72.

These are recorded as failures of the registered criterion, not of the lineage's preservation.

## 70.5 Experiment B synthesis: which failure was it?

| failure type (directive B) | evidence here |
|---|---|
| insufficient observations | **Yes, for the constructive supervisor.** Exact on 64–128 observed inputs, lost elsewhere. Remedied by observing the whole domain (self-distillation) in T, H and HT |
| inaccessible information | Measured by d1. Readout-only acquisition is 0.28–0.57 and accessibility predicts it (ρ 0.83) |
| insufficient representational capacity | Null-space capacity is exhausted after about 4 heads (51 → 12). P_L's pre-MLP state has rank 6 |
| missing mechanisms | P_L acquires poorly by every method (≤ 0.61), which is consistent with log-lift encoding lacking G's structure |
| inappropriate optimization method | **Yes, for programmed learners under AdamW**: one step destroys them (docs 68, 70). Reclamation, which uses no native step, succeeds |
| locally destructive but globally productive paths | `cproj_relax` explored them in recoverable branches but rarely reached a committable state |
| fundamentally incompatible objectives | **Not found.** Every learner had a nonzero feasibility margin and at least one exactly preserving method |

## 70.6 Experiment F: did the developmental *mechanism* improve?

**No autonomous improvement of the mechanism was demonstrated.** All rules are programmed.

Within-run accumulation of observations (`cproj_active`) improved preservation of unobserved inputs from 0.63 to 0.90.
It did so mainly by rejecting more proposals, not by constructing better ones.

Across a lineage, the *learner's* capability changed: reclaimed units raised later-task accessibility in P. The
*supervisor's* algorithm did not change. **No recursive-self-improvement claim is made.**

## 70.7 Deviations and corrections

1. **The `reclaim` arm in Stage 1 was not exact.** The native weights were "frozen" by zeroing their gradients, but they
   stayed in the AdamW optimizer.
   - Weight decay, and in learners with optimizer history the historical first moment, kept moving them. Max
     |Δlogit| was 0.6–27, and identity fell as low as 0.76 (T_neither_304).
   - **`reclaim_fixed`** excludes native weights from the optimizer and uses a same-size block in the reclaimed slots.
     It is bitwise exact in 18 of 18. Both are reported; the original is kept.
   - The Stage-2 lineage implementation was already correct.
   - Universal-02/03 `head` and `expand` were unaffected, because their native weights had no gradient and were skipped.
2. **Stage 1b and 1b-R were registered after partial Stage-1 results**, and are labelled as such.
3. **Active-observation rejection rates** were not logged per window (prediction 8).
4. **The main sweep was stopped once** by the 2-hour background limit (172 of 216 done) and was resumed by skipping
   completed runs. Runs are written atomically at completion.
5. **The judgment rule** predates Stage 1b, so it could not choose distillation.

## 70.8 What Universal-10 Stage 1–2 establishes

1. **Native in-place plasticity with exact preservation is possible in actual historical learners.** In hybrids it was
   exact at three seeds. In trained learners it held at about 0.99 with exactness at one seed. It requires the
   developmental system to **use its own original computation as a teacher over the whole input space**.
2. **Constraining a finite set of observations is gamed.** The theorem that finite observations cannot certify
   preservation shows up directly in practice: exact on what is watched, broken elsewhere.
3. **Different construction histories need different methods:**
   - programmed learners have certified-unused capacity and fragile weights, so reclamation (exact, no growth) works;
   - hybrids accept native distillation;
   - trained learners accept distillation approximately;
   - expansion works everywhere but grows.
4. **Cheap diagnosis** (80 s in total) identifies those regimes before intervention: feasibility margin, certified dead
   units, accessibility. Only partly, though: first-order leakage underestimates cumulative leakage.
5. **Capacity is finite and is consumed.** Each acquired interface costs 13 null-space dimensions, and reclaimable units
   are used up in one task. Sustained development will need reorganisation or consolidation, not only addition.

## 70.9 Plain-language synthesis (KISS; 190 words)

We asked whether real neural networks can learn new mathematics while keeping everything they already know, by
supervising how they change. We first built a supervisor that only allowed weight changes that left the old answers
unchanged on a set of watched examples. It worked perfectly on the watched examples, but the network then broke the
old skill everywhere else: it learned to satisfy its watcher. What did work was different. While learning, the network
was repeatedly asked to keep giving its own original answers on randomly chosen inputs drawn from everything it could
see. In the mixed (programmed + trained) networks, this produced new skill with no change at all to the old answers on
any of 9,126 possible inputs, at three random seeds. In programmed networks, a different approach worked: reusing
internal units that are provably never used, which gave exact preservation and strong new skill without making the
network bigger. Over four tasks, old skills stayed exactly intact, but available spare capacity ran out. The
developmental rules were written by us. The system did not improve its own methods.

## 70.10 Social summary (about 280 characters)

Real networks learned new math while keeping old answers exactly unchanged on all 9,126 inputs, by teaching themselves
their own original answers as they learned. Watching a few examples wasn't enough: networks gamed the watcher. Spare
capacity runs out. No self-improvement claimed.
