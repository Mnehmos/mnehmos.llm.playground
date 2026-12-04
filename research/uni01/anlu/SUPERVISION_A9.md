# UNI01-ANLU Amendment 9 (revised): supervision log

Every boundary is 25 updates. All values are dev, unscaffolded, and scored against the true
dictionary. Boundary-level numbers are in `results/a9/<arm>_s<seed>/b<t>.json`, and the screen
table comes from `a9tab.py`.

**Screen procedure.** The phase-1 recipe is fixed by registration, so no decision waits between
screen boundaries. Each arm is inspected as its boundaries land, and halts itself on a
preservation alarm (G < 190, incumbent < 0.95, parent digest changed, or NaN). No alarm has fired.

## Screen, seed 0, tier A (B, I1, I2, I6), b0–b16

**b0.** Every arm reproduces `anlu_o_b068` exactly, except I2, whose rank-8 truncation of R lowers
G4a from 0.62 to 0.59 and Q6c substitution from 0.82 to 0.68. That start cost was registered.

**Shared at b0, the Stage O deficiencies on the new instruments:**
- SemCor sense selection 0.34 against a most-frequent-sense (MFS) baseline of 0.73;
- counterfactual transfer 0.25;
- unseen definitions MRR 0.016 (chance 0.003);
- composition headedness 0.47;
- sense-conditioned hierarchy on minor senses 0.47.

### b2–b6: an expansion shock, common to every arm

Moving from T1 to T2 interferes with what T1 established:

| Measure | b0 | b2 | b6 |
|---|---|---|---|
| G2a on T1 | 0.96 | 0.56–0.65 | 0.66–0.69 |
| G3a_dom on T1 | 0.71 | 0.60 | 0.55–0.58 |

- **I6's distillation does not prevent the shock:** G2a_T1 0.68 against 0.66 at b6.
- **C/D rise in every arm,** from 58/52 to 72–85 / 60–70. The new ontology training is not what
  costs procedure here.

### b8–b16

| b16, seed 0 | B | I1 | I2 | I6 |
|---|---|---|---|---|
| Q2 accuracy (MFS 0.73) | 0.40 | 0.67 | 0.39 | 0.38 |
| Q2 minor-sense accuracy | 0.32 | **0.26** | 0.35 | 0.34 |
| Q2 predicted = MFS | 0.42 | **0.75** | 0.39 | 0.39 |
| Q6a minor-sense accuracy | 0.22 | 0.22 | 0.20 | 0.22 |
| token → own word (cosine) | 0.63 | **0.80** | 0.64 | 0.63 |
| G4a / G4b | 0.69 / 0.79 | 0.69 / 0.80 | 0.67 / 0.72 | 0.71 / 0.81 |
| Q8 token, minor senses (isolated word) | 0.57 (0.52) | 0.51 (0.52) | 0.58 (0.54) | 0.54 (0.50) |
| G2a_T1 / G3a_dom_T1 / G4a_T1 | 0.76 / 0.58 / 0.76 | 0.76 / 0.56 / 0.74 | 0.79 / 0.58 / 0.70 | 0.80 / 0.60 / 0.76 |
| Q1 MRR | 0.032 | **0.054** | 0.042 | 0.036 |
| G1a | 0.95 | **0.99** | 0.95 | 0.95 |
| C / D / G | 84 / 69 / 195 | 77 / 59 / 200 | 80 / 63 / 200 | 83 / 70 / 200 |

**Deficiency diagnosed at b16: I1 has not learned sense discrimination, even on its training
sentences.**
- Measured on SemCor *train* items, I1's minor-sense accuracy is 0.28 (B: 0.33). Its sense loss is
  still 1.43.
- Its overall accuracy rose only by moving toward the most frequent sense.
- Its tokens moved *toward* their word's identity (cosine 0.65 → 0.80).
- The concepts of one word's senses are close: mean definition cosine 0.56.

This is a failure to learn, not to generalize. Three candidate causes:
1. the token representation is dominated by the word's own features, and ±3 tokens of context
   contribute little (tier B: I1+I3);
2. the identity objective still pulls the token to the isolated word, which is one of its
   positives (tier B: I1+I5 moves identity to its own head);
3. capacity (tier B: I1+I4).

**Unexpected gains in I1:** identity (0.99) and unseen definitions (MRR 0.054 against 0.032).
Gold SemCor contexts give words richer use-based representations, even though they are not
sense-specific.

### Diagnosis continued, and amendments A9.1 and A9.2

**Is the sense distinction learnable from these data at all?** References on SemCor dev:
- **kNN on context-word overlap:** accuracy 0.728, minor senses 0.297.
- **Linear probes on the trunk's token state:** they fit train (0.53–0.56 minor) but reach only
  0.27–0.30 on dev.
- **Fine vs coarse:** 308 of the 434 dev minor items are *fine* distinctions: same part of speech
  as the MFS, path similarity ≥ 0.1.
- **Registered as A9.1:** a coarse/fine split, with phase-2 sense gates on coarse distinctions.
  Fine distinctions are reported, not gated.

**Secondary rescoring, b16 seed 0** (not a qualification reading):

| | B | I1 | I2 | I6 | I1+I3 | I1+I4 | I1+I5 | B b0 |
|---|---|---|---|---|---|---|---|---|
| Q2 coarse minor (n≈79) | **0.46** | 0.37 | 0.38 | 0.44 | 0.33 | 0.38 | 0.29 | 0.33 |
| Q2 fine minor (n≈323) | 0.29 | 0.23 | 0.35 | 0.31 | 0.23 | 0.22 | 0.24 | 0.33 |
| Q6a coarse minor | 0.29 | 0.31 | 0.21 | 0.24 | 0.20 | 0.31 | 0.21 | 0.40 |
| Q8 token, coarse minor | 0.58 | 0.50 | 0.65 | 0.65 | 0.48 | 0.52 | 0.58 | 0.56 |

**Mechanism found in the objective.** The sense InfoNCE contrasts each token with the union of the
batch's senses. That is about 250 candidates, of which about 3 are the item's own word's other
senses. What the model learns from it is *which word*, not *which sense*, and the evaluation asks
for the second. This matches the token drift toward word identity under I1.

**Second cause, specific to SemCor:** frequency imbalance pulls the choice toward the MFS. I1's
coarse accuracy (0.37) is below B's (0.46).

**Intervention.** Registered as A9.2 (§9): I7, a within-word contrast, plus sense-balanced
sampling as a separate arm.
- At b068, the within-word loss is 1.39 on top of the global 4.02, so it is a substantial signal
  that was missing.
- Gradient-checked: worst relative error 1e-5.
- Arms: I7, I1+I7, I1+I7+bal, 2 seeds, started while the screen's seed 1 finishes.

## Screen tier A: qualification at b16 (both seeds, §5.1, registered readings)

| Arm | Target | Result (mean; seed 0, seed 1) | No-harm | Decision |
|---|---|---|---|---|
| I1 | Q2 minor +0.10, Q6a minor +0.05 | Q2 minor −0.075 (−0.065, −0.085); Q6a minor −0.007 | ok | **not qualified** |
| I2 | G4a +0.05, Q8 token minor +0.05 | G4a −0.023; Q8 +0.035 (+0.015, +0.055) | **G4a_T1 −0.054 fails** | **not qualified** |
| I6 | retention +0.03, no Q2/Q6a/G4a loss > 0.03 | retention +0.008 (+0.019, −0.003) | ok | **not qualified** |

- **Predictions:** A9-P1 (I1), A9-P2 (I2) and A9-P6 (I6) are refuted.
- **I1:** reproduces in both seeds the seed-0 mechanism of §9.1. Sense choice collapses toward the
  MFS, and minor-sense accuracy falls.
- **I2:** gains on the sense-conditioned hierarchy (Q8) in both seeds, but too little. It costs T1
  hierarchy retention through the rank-8 truncation.
- **I6:** the distillation does not protect T1 against the expansion shock.

None of the three joins the lineage. Tier B (I3, I4, I5, each paired with I1) and A9.2 (I7) are
still running.

## A9.2 early boundaries, seed 0 (b2–b6)

| b6, seed 0 | B | I7 | I1 | I1+I7 |
|---|---|---|---|---|
| Q2 accuracy | 0.370 | 0.380 | 0.633 | 0.649 |
| Q2 minor | 0.331 | 0.338 | 0.284 | 0.261 |
| Q2 coarse minor (n≈79) | — | 0.430 (b4 0.494) | — | 0.380 |
| Q2 predicted = MFS | 0.372 | 0.379 | 0.695 | **0.730** |
| G1a / G2a_T1 | 0.951 / 0.658 | 0.920 / 0.607 | 0.986 / 0.635 | 0.975 / 0.591 |

**Reading:**
- On WordNet examples (I7 vs B), the within-word term gives a small, unstable gain on coarse
  senses. It costs identity (−0.03) and T1 definitions (−0.05).
- On SemCor (I1+I7 vs I1), the within-word term *strengthens* the frequency prior: predicted = MFS
  rises from 0.70 to 0.73. A within-word softmax trained on frequency-imbalanced data learns the
  prior.
- This makes the balanced arm (I1+I7+bal) the decisive test of the second cause.

The recipe is registered and fixed, so there is no intervention mid-screen.

## Screen tier B: qualification at b16 (both seeds, comparator I1)

| Arm | Target | Result (mean; seed 0, seed 1) | No-harm | Decision |
|---|---|---|---|---|
| I1+I3 (K=6) | Q2 or Q6a minor +0.03 | Q2 minor +0.000 (−0.012, +0.012); Q6a minor −0.038 | **C+D 114 vs 136, 120 vs 181: fails** | **not qualified** |
| I1+I4 (H2=64) | any of Q2 minor / G4a / G2a +0.03, Q1 ×10, C+D +10 % | all within ±0.01; Q1 ×1.0; C+D ×0.94 | ok | **not qualified** |
| I1+I5 (factor) | Q2 minor +0.03 with G1a within 0.01 | Q2 minor +0.004 (−0.010, +0.017); G1a +0.008 | C+D 146 vs 181 (seed 1) fails | **not qualified** |

**Predictions:**
- A9-P3 (I3) and A9-P5 (I5) are refuted.
- A9-P4 (I4 does not qualify) holds, but its corollary does not: I4 did not protect C/D.

**Caveat on C+D.** A single-boundary C+D reading is noisy. I1 itself reads 136 at seed 0 and 181 at
seed 1. I1+I3 is below its comparator in both seeds, so its C/D cost is likely real. I1+I5's
failure rests on I1's high seed-1 reading. Neither changes the outcome, since the targets were not
met.

**Screen conclusion.**
- No phase-1 intervention qualifies.
- Wider context, more capacity, and separate identity heads change nothing about sense choice,
  because the training objective did not ask for sense choice (§9.1). They are being tested against
  a deficiency they cannot address.
- The A9.2 arms address it directly; their seed 1 is running.

**A9.2 at b16, seed 0 (seed 1 pending):**
- **I7 vs B:** Q2 minor 0.358 vs 0.323, coarse 0.456. Identity costs 0.04 (G1a 0.909) and T1
  definitions 0.06.
- **I1+I7 vs I1:** Q2 minor 0.279 vs 0.259; predicted = MFS 0.76. Q6a coarse 0.41.
- **I1+I7+bal, at b5:** predicted = MFS falls to 0.36, as intended, but overall accuracy falls to
  0.37. Minor 0.34–0.36 is only slightly above chance (≈ 0.32): with the prior removed, the context
  evidence alone is weak. C/D dipped to 52/38 at b5; watching.

### Diagnostic: does context evidence add to the sense prior?

`tests/diag_prior_context.py` is a diagnostic, not a qualification reading. Its decision rule is
argmax over senses of cos/τ + log p(s|w), where τ = 0.1 is the training temperature and the prior
comes from SemCor-train counts with add-one smoothing. Everything was fixed in advance; nothing is
tuned on dev. The 1500 SemCor dev items include 436 minor and 101 coarse; MFS accuracy is 0.709.

| Checkpoint | Context: accuracy / minor / coarse | Context + prior: accuracy / minor / coarse |
|---|---|---|
| B b0 | 0.368 / 0.335 / 0.366 | 0.653 / 0.222 / 0.267 |
| B b16 | 0.381 / 0.321 / 0.386 | 0.663 / 0.239 / 0.267 |
| I1 b16 | 0.654 / 0.273 / 0.356 | 0.715 / 0.183 / 0.238 |
| I7 b16 | 0.380 / 0.330 / 0.406 | 0.661 / 0.252 / 0.307 |
| I1+I7 b16 | 0.677 / 0.284 / 0.366 | **0.722** / 0.200 / 0.277 |
| I1+I7+bal b7 | 0.409 / 0.369 / **0.465** | 0.672 / 0.222 / 0.307 |

**Reading:**
- No learner's context evidence adds more than about +0.01 to the prior (best: 0.722 against MFS
  0.709). The learner-free kNN reference adds +0.017.
- What the learned token states encode about sense is real but weak: context-only accuracy on
  coarse items is 0.39–0.47, against chance ≈ 0.32.
- The balanced arm has the strongest context-only coarse signal (0.465 at b7) and is still rising.

## A9.2: qualification at b16 (both seeds, §9.4)

| Arm | Target | Result (mean; seed 0, seed 1) | No-harm | Decision |
|---|---|---|---|---|
| I7 vs B | Q2 coarse +0.05 and Q2 minor +0.03 | coarse −0.006 (+0.000, −0.013); minor +0.021 (+0.035, +0.007) | G2a_T1 −0.057; C+D seed 1 | **not qualified** |
| I1+I7 vs I1 | same | coarse +0.051 (+0.089, +0.013); minor +0.017 (+0.020, +0.015) | **G2a_T1 −0.077 fails** | **not qualified** |
| I1+I7+bal vs I1+I7 | Q2 coarse +0.05, Q2 acc ≥ −0.05 | coarse +0.063 (**−0.025**, +0.152); Q2 acc −0.259 | ok | **not qualified** |

**Predictions:**
- A9-P9 is refuted. The within-word contrast moves minor-sense accuracy by about +0.02 and costs
  T1 definitions 0.06–0.08, because the shared heads are pulled toward fine sense distinctions.
- A9-P10 holds as stated: balancing removes the prior and the overall accuracy goes with it.
- A9-P11 holds: fine minor accuracy stays below 0.35 in every arm.

**What the screen established, over 10 arms × 2 seeds:**
- With this learner and these data (median 37 SemCor sentences per word), the token states carry
  only weak context evidence for sense. Context-only coarse accuracy is 0.39–0.47 against chance
  0.32, and combined with the prior it adds at most about +0.01 over the MFS.
- Changes to receptive field, capacity, factorization, relation parameterization, distillation and
  the contrast itself do not change this.
- The limit is the evidence available per sense, not the architecture of the sense readout.

## Phase 2 decision

No intervention qualified, so per §6.1 the lineage is **L = B**.
- **C-conv matching count:** L's multi-token encodings at b1 are 1063.0 sentences per update,
  measured over 5 updates with the trunk call instrumented (single-token words-alone encodings, 391
  per update, are excluded). This is recorded in `results/a9/lineage_cfg.json`.
- **Gates:** the A9.1 gates are in `run_a9p2.py`.
- **Expected outcome:** the O′ sense gates (Q2 coarse ≥ 0.50) are not expected to be reachable, so
  the registered stall rule is expected to stop L.
- **What phase 2 decides:** the registered question of whether L's representations are semantic
  rather than associative. This is measured by the three controls at matched expenditure, the head
  refit, and Claim 2.

## Phase 2, b0–b4 (L, C-shuffle, C-frozen, C-conv)

| b3–b4 | L | C-shuffle | C-frozen | C-conv |
|---|---|---|---|---|
| G2a (true definitions) | 0.41 | **0.03** | 0.43 | 0.30 |
| Q6c substitution follows | 0.83 | 0.65 | 0.78 | 0.79 |
| G4a | 0.69 | 0.62 | 0.67 | 0.60 |
| Q2 coarse minor | 0.46 | **0.49** | 0.47–0.52 | 0.33 |
| Q6a coarse minor | 0.26 | **0.48** | 0.45 | 0.36 |

**Reading:**
- **Definitions are learned only from correct definitions.** C-shuffle's G2a is 0.03; its Q6c and
  G4a are lower than L's.
- **The coarse-sense readings do not need correct definitions.** C-shuffle and C-frozen meet or beat
  L on them.
- **Diagnosed:** 74 % of Q2 and 89 % of Q6a coarse items are cross-POS, so these readings mostly
  measure part-of-speech typing. Registered as A9.3; no change to the running procedure.
- **Expansion shock** again in L: G2a falls from 0.51 to 0.39 at b3, then recovers to 0.41.

## Phase 2, b8: block-end analysis

| b8 | L | C-shuffle | C-frozen |
|---|---|---|---|
| G2a | **0.531** | 0.014 | 0.424 |
| Q1 MRR (unseen definitions) / top-10 | **0.032 / 0.063** | 0.009 / 0.012 | 0.020 / 0.043 |
| Q6c substitution follows | **0.841** | 0.548 | 0.794 |
| Q7 composition head AUC | **0.611** | 0.498 | 0.582 |
| G4a / G4b | **0.699 / 0.781** | 0.593 / 0.612 | 0.679 / 0.760 |
| G3a_dom | 0.275 | 0.235 | 0.262 |
| C / D / G | 85 / 71 / 194 | 58 / 53 / 199 | 61 / 53 / 196 |

**Claim 2, the ANLU geometric signatures:**
- Novel compositions are **not** separated from incoherent phrases in any arm. AUCs are 0.45–0.61,
  and the only one above 0.6 is a norm effect.
- Known single words are separated from novel two-word phrases mainly by **norm** (AUC 0.86–0.93),
  and that holds equally in C-shuffle. This is a length artifact, not a semantic signature.
- **Claim 2 is not supported at b8.**

**Reading:** L beats both controls on every definition-dependent measure: G2a, Q1, Q6c
substitution, Q7 headedness and hierarchy.
- **Against C-shuffle:** the margin is large. Correct definitions are what L uses for these
  measures.
- **Against C-frozen:** the margin is modest (G2a +0.11, Q6c +0.05, Q1 +0.012). Most of L's
  competence is in its heads on a trunk that was already trained.
- **Absolute levels are low:** Q1 top-10 is 0.06 against the 0.15 gate, and G3a_dom is 0.28 against
  0.60.

C-conv is behind; its first head refit comes at b16.

## Phase 2, b9–b18

**Controls stopped by the registered stall rule:**
- C-shuffle at b11, satisfaction 0.61;
- C-frozen at b16, satisfaction 0.74.

L is still improving at b18 (satisfaction 0.79), and C-conv continues.

**b16 head refit:** the trunk is frozen, then the heads are retrained for 100 updates on the true
dictionary.

| b16 | L native | L refit | C-frozen native | C-frozen refit |
|---|---|---|---|---|
| G2a | 0.652 | **0.701** | 0.389 | 0.392 |
| Q1 top-10 | 0.083 | 0.079 | 0.031 | 0.035 |
| G4a / G4b | 0.690 / 0.793 | 0.691 / 0.801 | 0.676 / 0.772 | 0.673 / 0.772 |
| Q6c substitution follows | 0.881 | 0.873 | 0.802 | 0.786 |
| Q7 head AUC | 0.651 | 0.662 | 0.598 | 0.596 |

**Reading:**
- **Between b8 and b16 the trunk became necessary.** L's G2a margin over C-frozen grew from 0.11 to
  0.26, and Q1 top-10 is now 2.6× C-frozen's.
- **Refitting the heads cannot recover it.** The frozen trunk's refit stays at 0.39, while L's
  refit rises to 0.70.
- **So it is the trunk's representations, not the heads, that carry the definition knowledge,**
  and they are causally needed for definition retrieval, substitution and headedness.
- **Claim 2 is still not supported at b16:** novel vs incoherent AUCs are 0.49–0.61, and the one
  at 0.61 is again norm.

## Phase 2, b19–b41: end

- **L:**
  - G2a rose to 0.89 (T1 0.91), G3a_dom to 0.48 and G1b to 0.97.
  - G1c stayed at 0.88–0.89, so the scaffold never halved.
  - Q1 top-10 peaked at 0.09 at b16–b32, and was 0.055 at b41.
  - G4a stayed between 0.69 and 0.71.
  - Satisfaction peaked at 0.80 at b31–b32, then the stall rule fired at b41: no 0.01 gain in 8
    boundaries.
- **C-conv** was stopped at L's length. Its native G2a is 0.03. Its head refit fell from 0.38 at b16
  to 0.25 at b32: conventional training on the same text erodes the definition knowledge that was
  in the start state.
- **A9.3 split:** on same-POS items, L never exceeds C-shuffle (Q2 0.26 against 0.32 at b11, n = 31).
  No semantic sense competence is established.

**Stall diagnosis.**
- **The gates still open:**
  - Q1 top-10: 0.055–0.09 against 0.15;
  - G3a_dom: 0.48 against 0.60;
  - G4a: 0.71 against 0.85;
  - the sense gates, which A9.3 shows cannot be read as semantic.
- **What the next amendment needs is in REPORT_A9.md §7:**
  - sense data at a scale where a learner-free reference beats the MFS;
  - a trunk-carried hierarchy objective;
  - a generative pathway.
- None is registered or run here.
